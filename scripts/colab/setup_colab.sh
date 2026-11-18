#!/usr/bin/env bash
# Colab 会话第一步：解包 + 装环境 + 下模型（Day 31）。
#
#   bash /content/agentic_rl/scripts/colab/setup_colab.sh
#
# 和云主机版 setup.sh 的差别：
#   - Colab 新镜像系统 python 是 3.13，verl 0.9.1 要求 <3.13，故用 uv 建 /content/venv（3.12）；
#   - 模型直接从 HuggingFace 拉（Colab 在美国，200MB/s 比读 Drive FUSE 还快）；
#   - torch 的 CUDA 版本按驱动自动选：驱动支持 CUDA 13 用 cu130，否则 cu128。
# 环境在每次新会话都要重装（Colab 的 /content 不持久），约 8–10 分钟。
set -euo pipefail

ROOT=${ROOT:-/content/agentic_rl}
BUNDLE=${BUNDLE:-/content/drive/MyDrive/agentic_rl/agentic_rl.tgz}
MODEL=${MODEL:-/content/models/Qwen3-1.7B}
VERL_DIR=${VERL_DIR:-/content/verl}
LOG=${LOG:-/content/logs/setup_colab.log}
mkdir -p /content/logs /content/models /content/hf

trap 'rc=$?; if [ $rc -ne 0 ]; then echo "!! setup_colab.sh 异常退出 (exit=$rc)，检查 ${LOG}"; tail -n 30 "${LOG}" 2>/dev/null || true; fi; exit $rc' EXIT

exec > >(tee -a "${LOG}") 2>&1
echo "==================== $(date '+%F %T') colab setup ===================="

echo "[1/7] $(date '+%H:%M:%S') == 机器 =="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
CUDA_VER=$(nvidia-smi | grep -oE 'CUDA Version: [0-9]+\.[0-9]+' | head -1 | grep -oE '[0-9]+\.[0-9]+' || true)
echo "驱动支持的 CUDA: ${CUDA_VER:-unknown}"
free -g | head -2
df -h /content | tail -1
echo "CPU 核数: $(nproc)"

echo "[2/7] $(date '+%H:%M:%S') == 解包代码 =="
if [ ! -d "${ROOT}/src/agentic_rl" ]; then
  [ -f "${BUNDLE}" ] || { echo "!! 找不到 ${BUNDLE}：先把 make_bundle.sh 的产物传到 Drive"; exit 1; }
  mkdir -p "${ROOT}"
  tar -xzf "${BUNDLE}" -C /content
  # 包内顶层目录固定叫 agentic_rl
  [ -d /content/agentic_rl ] || { echo "!! 包结构不对，缺 /content/agentic_rl"; exit 1; }
fi
echo "仓库: $(ls "${ROOT}" | wc -l) 个顶层条目"
ls "${ROOT}/data/processed" "${ROOT}/data/datasets" 2>/dev/null | head -8

echo "[3/7] $(date '+%H:%M:%S') == Python 3.12 环境 =="
PY_VER=$(python -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')
VENV=${VENV:-/content/venv}
echo "系统 python ${PY_VER}，目标 venv: ${VENV}"
# verl 0.9.1 要求 python <3.13，Colab 新镜像已是 3.13：用 uv 装一个独立 3.12 建 venv，
# 不碰系统 python（Colab 自己的 numpy/pandas/cuda 绑定还留给它），所以装完无需重启 Colab 会话。
if [ "${PY_VER%%.*}" -ge 3 ] && [ "${PY_VER#*.}" -ge 13 ]; then
  command -v uv >/dev/null || pip install -q uv
  UV=$(command -v uv)
  [ -x "${VENV}/bin/python" ] || "${UV}" venv --python 3.12 "${VENV}"
  PIP="${UV} pip install --python ${VENV}/bin/python"
else
  PIP="pip install"
fi
PY="${VENV}/bin/python"
[ -x "${PY}" ] || PY=python
echo "使用解释器: ${PY} ($(${PY} --version))"

echo "[4/7] $(date '+%H:%M:%S') == 安装 torch / vllm（约 3–5 分钟）=="
TORCH_VER=${TORCH_VER:-2.11.0}
VLLM_VER=${VLLM_VER:-0.24.0}
if [ -n "${CUDA_VER}" ] && [ "${CUDA_VER%%.*}" -ge 13 ]; then
  TORCH_CUDA=${TORCH_CUDA:-cu130}
else
  TORCH_CUDA=${TORCH_CUDA:-cu128}
fi
echo "目标版本: torch ${TORCH_VER}+${TORCH_CUDA} / vllm ${VLLM_VER}"

${PIP} -q --index-url "https://download.pytorch.org/whl/${TORCH_CUDA}" "torch==${TORCH_VER}"
echo "  torch 安装完成 ($(date '+%H:%M:%S'))，开始安装 vllm..."
${PIP} -q "vllm==${VLLM_VER}"
echo "  vllm 安装完成 ($(date '+%H:%M:%S'))"

echo "[5/7] $(date '+%H:%M:%S') == 安装 verl 与依赖 =="
if [ ! -d "${VERL_DIR}/verl" ]; then
  curl -sL --retry 3 -o /tmp/verl.tgz \
    "https://codeload.github.com/volcengine/verl/tar.gz/refs/tags/v0.9.1"
  mkdir -p /tmp/verlx && tar -xzf /tmp/verl.tgz -C /tmp/verlx
  mv /tmp/verlx/verl-0.9.1 "${VERL_DIR}"
  rm -rf /tmp/verlx /tmp/verl.tgz
fi
${PIP} -q --no-deps -e "${VERL_DIR}"
${PIP} -q "ray[default]" hydra-core tensordict codetiming dill pandas peft \
  torchdata pylatexenc accelerate pyarrow sympy orjson datasets
${PIP} -q "git+https://github.com/Ascend/TransferQueue.git" || \
  echo "!! transfer_queue 装失败（只有用到 transfer queue 后端才会报错）"
${PIP} -q --no-deps -e "${ROOT}"

echo "[6/7] $(date '+%H:%M:%S') == 下载模型与准备数据 =="
if [ ! -f "${MODEL}/config.json" ]; then
  HF_HOME=/content/hf HF_HUB_DISABLE_PROGRESS_BARS=1 "${PY}" - <<PY
from huggingface_hub import snapshot_download
path = snapshot_download("Qwen/Qwen3-1.7B", local_dir="${MODEL}", max_workers=4)
print("model downloaded:", path)
PY
fi
du -sh "${MODEL}"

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

cd "${ROOT}"
for f in gsm8k_train_tool.parquet math_train_tool.parquet; do
  [ -f "data/processed/${f}" ] || "${PY}" scripts/build_tool_data.py --dataset all --out-dir data/processed
done
ls -lh data/processed/

echo "[7/7] $(date '+%H:%M:%S') == 自检 =="
"${PY}" - <<'PY'
import os, sysconfig, torch, vllm, verl, sympy, pyarrow, datasets, ray, agentic_rl
print(f"torch {torch.__version__} cuda={torch.version.cuda} available={torch.cuda.is_available()}")
print(f"vllm {vllm.__version__} verl ok, agentic_rl ok")
inc = sysconfig.get_paths()["include"]
assert os.path.isfile(os.path.join(inc, "Python.h")), f"缺 Python.h ({inc})，triton JIT 会崩"
cap = torch.cuda.get_device_capability(0)
archs = torch.cuda.get_arch_list()
print(f"gpu0 {torch.cuda.get_device_name(0)} sm_{cap[0]}{cap[1]} (VRAM={torch.cuda.get_device_properties(0).total_memory // (1024**2)} MiB)")
match = None
for item in archs:
    if not item.startswith("sm_"):
        continue
    # sm_90 → (9,0)，sm_120 → (12,0)：三个数字要按前两位拆，否则 120 会被读成 1/20
    num = item[3:]
    major, minor = (int(num[0]), int(num[1:])) if len(num) == 2 else (int(num[:2]), int(num[2:]))
    if major == cap[0] and minor <= cap[1]:
        match = item
        break
assert match, f"torch wheel 不含可跑 sm_{cap[0]}{cap[1]} 的 kernel"
print(f"用 {match} 的 kernel 跑 sm_{cap[0]}{cap[1]}")
PY
"${PY}" -c "import verl.trainer.main_ppo; print('main_ppo import ok')"

echo "==================== $(date '+%F %T') 完成 ===================="
echo "解释器：${PY}（无需重启 Colab 会话，直接跑下一步即可）"
echo "下一步：bash ${ROOT}/scripts/colab/train_colab.sh   （或 eval_colab.sh）"
