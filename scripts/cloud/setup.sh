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
VENV=${VENV:-${ROOT}/venv}
LOG=${ROOT}/logs/setup.log
mkdir -p "${ROOT}/logs" "${ROOT}/data/datasets" "${DATA}"
exec > >(tee -a "${LOG}") 2>&1

echo "==================== $(date '+%F %T') setup ===================="

echo "== 机器 =="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
free -g | head -2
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

echo "== Python 环境 =="
if [ ! -x "${VENV}/bin/python" ]; then
  python3 -m venv "${VENV}"
fi
if ! "${VENV}/bin/python" -c "import vllm" >/dev/null 2>&1; then
  "${VENV}/bin/pip" install -q -i https://mirrors.aliyun.com/pypi/simple/ uv
  "${VENV}/bin/uv" pip install --python "${VENV}/bin/python" \
    -i https://mirrors.aliyun.com/pypi/simple/ vllm sympy pyarrow
fi
"${VENV}/bin/python" - <<'PY'
import torch, vllm
print(f"torch {torch.__version__} cuda={torch.version.cuda} available={torch.cuda.is_available()}")
print(f"vllm {vllm.__version__}")
assert torch.cuda.is_available(), "torch 看不到 GPU"
PY

echo "== verl =="
if ! "${VENV}/bin/python" -c "import verl" >/dev/null 2>&1; then
  if [ ! -d "${ROOT}/verl/.git" ]; then
    git clone -q --depth 1 --branch v0.9.1 https://github.com/verl-project/verl.git "${ROOT}/verl"
  fi
  # verl 的 pyproject 会拉 torch/vllm 的固定版本，和我们已装的可能冲突；
  # 先用 --no-deps 装本体，再单独补运行期依赖，缺什么冒烟时补什么。
  "${VENV}/bin/uv" pip install --python "${VENV}/bin/python" --no-deps -e "${ROOT}/verl"
  "${VENV}/bin/uv" pip install --python "${VENV}/bin/python" \
    -i https://mirrors.aliyun.com/pypi/simple/ \
    "ray[default]" hydra-core tensordict codetiming dill pandas peft torchdata \
    pylatexenc accelerate
fi
"${VENV}/bin/python" -c "import verl, ray; print('verl import ok')" 2>/dev/null || \
  echo "!! verl 还 import 不了，冒烟时按报错补依赖"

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
