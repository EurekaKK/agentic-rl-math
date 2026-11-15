#!/usr/bin/env bash
# Colab 会话第一步：解包 + 装环境 + 下模型（Day 31）。
#
#   bash /content/agentic_rl/scripts/colab/setup_colab.sh
#
# 和云主机版 setup.sh 的差别：
#   - 不打 venv（Colab 就是系统 python，装完即用）；
#   - 模型直接从 HuggingFace 拉（Colab 在美国，HF 比国内镜像稳得多）；
#   - torch 的 CUDA 版本按驱动自动选：驱动支持 CUDA 13 用 cu130，否则 cu128。
# 环境在每次新会话都要重装（Colab 的 /content 不持久），约 8–12 分钟。
set -euo pipefail

ROOT=${ROOT:-/content/agentic_rl}
BUNDLE=${BUNDLE:-/content/drive/MyDrive/agentic_rl/agentic_rl.tgz}
MODEL=${MODEL:-/content/models/Qwen3-1.7B}
VERL_DIR=${VERL_DIR:-/content/verl}
LOG=${LOG:-/content/logs/setup_colab.log}
mkdir -p /content/logs /content/models /content/hf

exec > >(tee -a "${LOG}") 2>&1
echo "==================== $(date '+%F %T') colab setup ===================="

echo "== 机器 =="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
CUDA_VER=$(nvidia-smi | grep -oE 'CUDA Version: [0-9]+\.[0-9]+' | head -1 | grep -oE '[0-9]+\.[0-9]+' || true)
echo "驱动支持的 CUDA: ${CUDA_VER:-unknown}"
free -g | head -2
df -h /content | tail -1
nproc

echo "== 解包代码 =="
if [ ! -d "${ROOT}/src/agentic_rl" ]; then
  [ -f "${BUNDLE}" ] || { echo "!! 找不到 ${BUNDLE}：先把 make_bundle.sh 的产物传到 Drive"; exit 1; }
  mkdir -p "${ROOT}"
  tar -xzf "${BUNDLE}" -C /content
  # 包内顶层目录固定叫 agentic_rl
  [ -d /content/agentic_rl ] || { echo "!! 包结构不对，缺 /content/agentic_rl"; exit 1; }
fi
echo "仓库: $(ls "${ROOT}" | wc -l) 个顶层条目"
ls "${ROOT}/data/processed" "${ROOT}/data/datasets" 2>/dev/null | head -8

echo "== torch / vllm =="
TORCH_VER=${TORCH_VER:-2.11.0}
VLLM_VER=${VLLM_VER:-0.24.0}
if [ -n "${CUDA_VER}" ] && [ "${CUDA_VER%%.*}" -ge 13 ]; then
  TORCH_CUDA=${TORCH_CUDA:-cu130}
else
  TORCH_CUDA=${TORCH_CUDA:-cu128}
fi
echo "用 torch ${TORCH_VER}+${TORCH_CUDA} / vllm ${VLLM_VER}"

python - <<PY
import torch, sys
print("colab 自带 torch:", torch.__version__, "cuda:", torch.version.cuda)
PY

pip install -q --index-url "https://download.pytorch.org/whl/${TORCH_CUDA}" "torch==${TORCH_VER}"
pip install -q "vllm==${VLLM_VER}"

echo "== verl =="
if [ ! -d "${VERL_DIR}/verl" ]; then
  curl -sL --retry 3 -o /tmp/verl.tgz \
    "https://codeload.github.com/volcengine/verl/tar.gz/refs/tags/v0.9.1"
  mkdir -p /tmp/verlx && tar -xzf /tmp/verl.tgz -C /tmp/verlx
  mv /tmp/verlx/verl-0.9.1 "${VERL_DIR}"
  rm -rf /tmp/verlx /tmp/verl.tgz
fi
pip install -q --no-deps -e "${VERL_DIR}"
pip install -q "ray[default]" hydra-core tensordict codetiming dill pandas peft \
  torchdata pylatexenc accelerate pyarrow sympy orjson datasets
pip install -q "git+https://github.com/Ascend/TransferQueue.git" || \
  echo "!! transfer_queue 装失败（只有用到 transfer queue 后端才会报错）"

echo "== 模型 =="
if [ ! -f "${MODEL}/config.json" ]; then
  HF_HOME=/content/hf python - <<PY
from huggingface_hub import snapshot_download
path = snapshot_download("Qwen/Qwen3-1.7B", local_dir="${MODEL}", max_workers=8)
print("model:", path)
PY
fi
du -sh "${MODEL}"

echo "== 评测数据 =="
DATA_DIR="${ROOT}/data/datasets"
mkdir -p "${DATA_DIR}"
# Colab 在美国，直接用 HuggingFace 官方源，比国内镜像稳
[ -f "${DATA_DIR}/gsm8k_test.parquet" ] || curl -sL --retry 5 --retry-all-errors -m 300 \
  -o "${DATA_DIR}/gsm8k_test.parquet" \
  "https://huggingface.co/datasets/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet"
[ -f "${DATA_DIR}/math500_test.jsonl" ] || curl -sL --retry 5 --retry-all-errors -m 300 \
  -o "${DATA_DIR}/math500_test.jsonl" \
  "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl"
wc -l "${DATA_DIR}/math500_test.jsonl"

echo "== 工具版训练数据（离线改造，不联网）=="
cd "${ROOT}"
for f in gsm8k_train_tool.parquet math_train_tool.parquet; do
  [ -f "data/processed/${f}" ] || python scripts/build_tool_data.py --dataset all --out-dir data/processed
done
ls -lh data/processed/

echo "== 自检 =="
python - <<'PY'
import torch, vllm, verl, sympy, pyarrow, datasets, ray
print(f"torch {torch.__version__} cuda={torch.version.cuda} available={torch.cuda.is_available()}")
print(f"vllm {vllm.__version__} verl ok")
cap = torch.cuda.get_device_capability(0)
archs = torch.cuda.get_arch_list()
print(f"gpu0 {torch.cuda.get_device_name(0)} sm_{cap[0]}{cap[1]}")
print(f"arch_list: {archs}")
match = None
for item in archs:
    if not item.startswith("sm_"):
        continue
    major, minor = int(item[3]), int(item[4:])
    if major == cap[0] and minor <= cap[1]:
        match = item
        break
assert match, f"torch wheel 不含可跑 sm_{cap[0]}{cap[1]} 的 kernel"
print(f"用 {match} 的 kernel 跑 sm_{cap[0]}{cap[1]}")
PY
python -c "import verl.trainer.main_ppo; print('main_ppo import ok')"

echo "==================== $(date '+%F %T') 完成 ===================="
echo "下一步：bash ${ROOT}/scripts/colab/train_colab.sh   （或 eval_colab.sh）"
