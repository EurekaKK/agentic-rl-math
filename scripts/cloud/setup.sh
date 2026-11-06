#!/usr/bin/env bash
# 云端会话的第一步：检查机器 + 装环境 + 下数据。幂等，可以重复跑。
#
#   bash scripts/cloud/setup.sh
#
# 设计原则：
#   - 什么都先检查再动手：环境在盘上会保留，第二次开机大部分步骤应该秒过；
#   - 失败就退出（set -e），并把进度写进 /root/logs/setup.log，方便冒烟前排查。
set -euo pipefail

ROOT=${ROOT:-/root}
MODEL=${MODEL:-${ROOT}/data/models/Qwen3-1.7B}
DATA=${DATA:-${ROOT}/data/processed}
REPO=${REPO:-${ROOT}/agentic_rl}
VENV=${VENV:-${ROOT}/verl/.venv}
LOG=${ROOT}/logs/setup.log
mkdir -p "${ROOT}/logs" "${ROOT}/data/datasets" "${DATA}"
exec > >(tee -a "${LOG}") 2>&1

echo "==================== $(date '+%F %T') setup ===================="

echo "== 机器 =="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
free -g | head -2
MEM_GB=$(free -g | awk '/^Mem:/{print $2}')
if [ "${MEM_GB}" -lt 40 ]; then
  echo "!! 只有 ${MEM_GB}GB 内存：智星云最高 16 核/48G，低于 40G 不要跑 GRPO（评测可以）"
fi
df -h / | tail -1
nproc

echo "== 基础工具 =="
for cmd in curl git tmux aria2c ninja; do
  command -v "${cmd}" >/dev/null || {
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
      curl git tmux aria2c ninja-build build-essential python3-pip python3.12-venv
    break
  }
done

echo "== Python 环境（verl 的锁文件说了算）=="
# 不自己先装 torch/vllm：verl v0.9.1 锁的是 torch 2.11 + vLLM 0.24（cu130），
# 拿 0.32 去跑它的 vLLM worker 属于「不支持的组合」，训练阶段崩起来比多下几 GB 更贵。
# 我们的评测脚本只用 vLLM 的 LLM.generate 和 transformers 的 chat template，
# 0.24 上一样能跑，所以 baselines 和训练共用一个环境。
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh || true
  export PATH="${HOME}/.local/bin:${PATH}"
fi
if ! command -v uv >/dev/null; then   # astral 装不上就退回 pip
  pip3 install -q -i https://mirrors.aliyun.com/pypi/simple/ uv
  export PATH="$(python3 -c 'import sysconfig; print(sysconfig.get_path("scripts"))'):${PATH}"
fi
if [ ! -d "${ROOT}/verl/.git" ]; then
  git clone -q --depth 1 --branch v0.9.1 https://github.com/verl-project/verl.git "${ROOT}/verl"
fi
cd "${ROOT}/verl"
export UV_INDEX_URL=${UV_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple/}
# 第一次会下载 ~8GB 依赖，盘保留之后重跑是秒过
uv sync --extra vllm --extra fsdp
# 我们自己代码的依赖（verl 的锁里没有）：判分要 sympy，parquet 要 pyarrow
uv pip install --python "${VENV}/bin/python" sympy pyarrow

echo "== 环境自检 =="
"${VENV}/bin/python" - <<'PY2'
import torch, vllm, sympy, pyarrow, verl
print(f"torch {torch.__version__} cuda={torch.version.cuda} available={torch.cuda.is_available()}")
print(f"vllm {vllm.__version__}")
assert torch.cuda.is_available(), "torch 看不到 GPU"
PY2

echo "== 模型 =="
if [ ! -f "${MODEL}/model.safetensors.index.json" ]; then
  mkdir -p "${MODEL}"
  cd "${MODEL}"
  aria2c -x 8 -s 8 --console-log-level=warn \
    "https://www.modelscope.cn/models/Qwen/Qwen3-1.7B/resolve/master/model-00001-of-00002.safetensors" \
    "https://www.modelscope.cn/models/Qwen/Qwen3-1.7B/resolve/master/model-00002-of-00002.safetensors"
  for f in config.json generation_config.json model.safetensors.index.json \
           tokenizer.json tokenizer_config.json vocab.json merges.txt; do
    curl -sL --retry 3 -o "${f}" \
      "https://www.modelscope.cn/models/Qwen/Qwen3-1.7B/resolve/master/${f}"
  done
fi
du -sh "${MODEL}"

echo "== 评测数据 =="
cd "${ROOT}/data/datasets"
[ -f gsm8k_test.parquet ] || curl -sL -o gsm8k_test.parquet \
  "https://hf-mirror.com/datasets/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet"
[ -f math500_test.jsonl ] || curl -sL -o math500_test.jsonl \
  "https://hf-mirror.com/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl"
du -sh "${ROOT}/data/datasets"

echo "== 训练数据 =="
if [ ! -f "${DATA}/gsm8k_train.parquet" ] || [ ! -f "${DATA}/math_train.parquet" ]; then
  cd "${REPO}"
  "${VENV}/bin/python" scripts/build_verl_data.py --dataset all --out-dir "${DATA}"
fi
du -sh "${DATA}"

echo "== 完成 =="
date '+%F %T'
