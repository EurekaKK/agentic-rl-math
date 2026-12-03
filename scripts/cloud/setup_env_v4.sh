#!/usr/bin/env bash
# 用 uv 装 vllm/verl 依赖：uv 并行下载 + 更快的解析器，比 pip 串行快一个数量级
# （2026-12-04 实测：pip 在阿里云源上装 vllm 的 65 个依赖，27 分钟没装完）。
set -uo pipefail
ROOT=${ROOT:-/root/autodl-tmp}
REPO=${REPO:-${ROOT}/agentic_rl}
V=${V:-${ROOT}/venv}
INDEX=${INDEX:-https://mirrors.aliyun.com/pypi/simple/}
VLLM_VER=${VLLM_VER:-0.24.0}
export UV_CACHE_DIR=${UV_CACHE_DIR:-${ROOT}/uvcache}
LOG=${ROOT}/logs/env4.log
say() { echo "== [$(date '+%H:%M:%S')] $*" | tee -a "${LOG}"; }

say "停掉旧 pip"
pkill -f "pip install" 2>/dev/null; sleep 2

say "装 uv"
"${V}/bin/pip" install -q --index-url "${INDEX}" uv || exit 1
UV="${V}/bin/uv"

say "uv 装 vllm 依赖（跳过 torch/nvidia 系，用镜像已有的 CUDA 库）"
REQS=$("${V}/bin/pip" show vllm | awk -F': ' '/^Requires:/{print $2}' | tr ',' '\n' \
       | sed 's/^ *//;s/ *$//' \
       | grep -vE '^(torch|torchaudio|torchvision|nvidia-[a-z0-9-]+)([=<>!].*)?$' | tr '\n' ' ')
say "依赖数：$(echo "${REQS}" | wc -w)"
"${UV}" pip install --python "${V}/bin/python" --index-url "${INDEX}" ${REQS} 2>&1 | tail -5 || say "!! 部分依赖失败"

say "uv 装 verl 依赖"
"${UV}" pip install --python "${V}/bin/python" --index-url "${INDEX}" \
  ray hydra-core tensordict codetiming dill pandas peft torchdata pylatexenc accelerate pyarrow sympy orjson datasets 2>&1 | tail -5
"${UV}" pip install --python "${V}/bin/python" --index-url "${INDEX}" --no-deps -e "${ROOT}/verl" 2>&1 | tail -2
"${UV}" pip install --python "${V}/bin/python" --index-url "${INDEX}" --no-deps -e "${REPO}" 2>&1 | tail -2

say "自检"
"${V}/bin/python" - <<'PY' 2>&1 | tee -a "${LOG}"
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "avail", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory // 1024**2, "MiB")
import vllm
print("vllm", vllm.__version__)
import verl.trainer.main_ppo
print("verl.main_ppo ok")
import agentic_rl
print("agentic_rl ok")
PY
say "完成"
