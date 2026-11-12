#!/usr/bin/env bash
# 上机前的只读检查：不装东西、不跑 GPU 任务，30 秒内告诉你环境齐不齐。
#
#   bash scripts/cloud/preflight.sh
set -uo pipefail

ROOT=${ROOT:-/root}
VENV=${VENV:-${ROOT}/venv}
REPO=${REPO:-${ROOT}/agentic_rl}
MODEL=${MODEL:-${ROOT}/data/models/Qwen3-1.7B}
DATA_DIR=${DATA_DIR:-${ROOT}/data/processed}

echo "== GPU =="
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
echo "CUDA: $(nvidia-smi | grep -oE 'CUDA Version: [0-9.]+' | head -1)"

echo "== 主机 =="
free -g | head -2
df -h "${ROOT}" | tail -1
echo "nproc: $(nproc)"

echo "== Python 环境 =="
if [ -x "${VENV}/bin/python" ]; then
  "${VENV}/bin/python" - <<'PY'
import importlib
for name in ("torch", "vllm", "verl", "ray", "sympy", "pyarrow"):
    try:
        mod = importlib.import_module(name)
        print(f"{name}: {getattr(mod, '__version__', 'ok')}")
    except Exception as exc:
        print(f"{name}: FAIL {type(exc).__name__}: {exc}")
try:
    import torch
    print(f"cuda_available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"gpu0: {torch.cuda.get_device_name(0)}")
except Exception as exc:
    print(f"cuda check failed: {exc}")
PY
else
  echo "!! 没有 ${VENV}/bin/python"
fi

echo "== 模型与数据 =="
ls -1 "${MODEL}" 2>/dev/null | head -3 || echo "!! 缺模型目录 ${MODEL}"
du -sh "${MODEL}" 2>/dev/null || true
ls -lh "${DATA_DIR}"/*.parquet 2>/dev/null || echo "!! ${DATA_DIR} 下没有 parquet"

echo "== 仓库 =="
if [ -d "${REPO}/.git" ]; then
  git -C "${REPO}" log --oneline -1
  git -C "${REPO}" status --short | head -5
else
  echo "!! ${REPO} 不是 git 仓库（sync.sh 不带 .git，正常）"
  ls "${REPO}" | head -5
fi

echo "== 正在跑的会话 =="
tmux ls 2>/dev/null || echo "tmux 里没有会话"
