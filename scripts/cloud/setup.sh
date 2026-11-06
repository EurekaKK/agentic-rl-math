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
      curl git tmux aria2 ninja-build build-essential python3-pip python3.12-venv
    break
  }
done

echo "== Python 环境（verl 锁定的版本，从国内镜像装）=="
# verl v0.9.1 锁定 torch==2.11.0 + vllm==0.24.0（cu130）。
# uv sync 会按 uv.lock 去 pypi.org 取元数据，国内网络会卡住；这里用同样的版本号
# 从阿里云装，效果等价：torch 从 pytorch-wheels/cu130 拿，其余走 pypi 镜像。
INDEX=https://mirrors.aliyun.com/pypi/simple/
TORCH_INDEX=https://mirrors.aliyun.com/pytorch-wheels/cu130/

if [ ! -x "${VENV}/bin/python" ]; then
  python3 -m venv "${VENV}"
fi
if ! command -v uv >/dev/null; then
  "${VENV}/bin/pip" install -q -i "${INDEX}" uv
  export PATH="${VENV}/bin:${PATH}"
fi
UV="${VENV}/bin/uv"

"${UV}" pip install --python "${VENV}/bin/python" --index-url "${INDEX}" \
  --find-links "${TORCH_INDEX}" "torch==2.11.0+cu130"
"${UV}" pip install --python "${VENV}/bin/python" --index-url "${INDEX}" \
  "vllm==0.24.0"
"${UV}" pip install --python "${VENV}/bin/python" --index-url "${INDEX}" --no-deps \
  -e "${ROOT}/verl"
"${UV}" pip install --python "${VENV}/bin/python" --index-url "${INDEX}" \
  "ray[default]" hydra-core tensordict codetiming dill pandas peft torchdata \
  pylatexenc accelerate pyarrow sympy

echo "== 环境自检 =="
"${VENV}/bin/python" - <<'PY2'
import torch, vllm, sympy, pyarrow
print(f"torch {torch.__version__} cuda={torch.version.cuda} available={torch.cuda.is_available()}")
print(f"vllm {vllm.__version__}")
assert torch.cuda.is_available(), "torch 看不到 GPU"
PY2
"${VENV}/bin/python" -c "import verl; print('verl import ok')" 2>/dev/null || \
  echo "!! verl import 失败，冒烟时按报错补依赖"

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
# 分片下载可能中途失败（aria2 只报第一个文件），按 index 逐个核对，缺什么补什么
for shard in $(python3 -c "import json;print(' '.join(sorted(set(json.load(open('${MODEL}/model.safetensors.index.json'))['weight_map'].values()))))"); do
  if [ ! -f "${MODEL}/${shard}" ]; then
    echo "补下载 ${shard}"
    curl -sL --retry 3 -o "${MODEL}/${shard}" \
      "https://www.modelscope.cn/models/Qwen/Qwen3-1.7B/resolve/master/${shard}"
  fi
done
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
