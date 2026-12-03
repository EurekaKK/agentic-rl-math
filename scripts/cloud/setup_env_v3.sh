#!/usr/bin/env bash
# 复用镜像自带的 CUDA 13 运行库（conda 里已有 nvidia-cublas/cudnn/cudart 等），
# 只装 torch 本体（--no-deps）+ vllm（--no-deps）+ verl，省掉 2–3GB 的重复下载。
#
#   tmux new -d -s env 'ROOT=/root/autodl-tmp bash scripts/cloud/setup_env_v3.sh > /root/autodl-tmp/logs/env3.log 2>&1'
set -uo pipefail
ROOT=${ROOT:-/root/autodl-tmp}
REPO=${REPO:-${ROOT}/agentic_rl}
V=${V:-${ROOT}/venv}
INDEX=${INDEX:-https://mirrors.aliyun.com/pypi/simple/}
TORCH_FILE=${ROOT}/wheels/torch-2.11.0+cu130-cp312-cp312-manylinux_2_28_x86_64.whl
VLLM_VER=${VLLM_VER:-0.24.0}
LOG=${ROOT}/logs/env3.log
say() { echo "== [$(date '+%H:%M:%S')] $*" | tee -a "${LOG}"; }

say "开始（复用系统 nvidia 库）"
[ -f "${TORCH_FILE}" ] || { say "缺 torch wheel：${TORCH_FILE}"; exit 1; }

say "torch（--no-deps，用镜像里的 cublas/cudnn）"
"${V}/bin/pip" install -q --no-deps "${TORCH_FILE}" || exit 1
"${V}/bin/python" - <<'PY' || exit 1
import torch
print("  torch", torch.__version__, "cuda", torch.version.cuda, "avail", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
PY

say "vllm ${VLLM_VER}（--no-deps）"
"${V}/bin/pip" install -q --index-url "${INDEX}" --no-deps "vllm==${VLLM_VER}" || exit 1
REQS=$("${V}/bin/pip" show vllm | awk -F': ' '/^Requires:/{print $2}' | tr ',' '\n' \
       | sed 's/^ *//;s/ *$//' \
       | grep -vE '^(torch|torchaudio|torchvision|nvidia-[a-z0-9-]+|flashinfer-[a-z]+)([=<>!].*)?$' \
       | tr '\n' ' ')
say "补装 vllm 依赖（跳过 torch 系与 nvidia 系）：$(echo "${REQS}" | wc -w) 个"
"${V}/bin/pip" install -q --index-url "${INDEX}" ${REQS} 2>&1 | tail -3 || say "!! 部分依赖失败，继续"

say "verl 0.9.1"
[ -d "${ROOT}/verl" ] || { mkdir -p "${ROOT}/verl_src"; curl -sL --retry 3 -m 300 -o "${ROOT}/verl_src/verl.tgz" https://codeload.github.com/volcengine/verl/tar.gz/refs/tags/v0.9.1 && tar -xzf "${ROOT}/verl_src/verl.tgz" -C "${ROOT}/verl_src" && mv "${ROOT}/verl_src/verl-0.9.1" "${ROOT}/verl"; }
"${V}/bin/pip" install -q --index-url "${INDEX}" --no-deps -e "${ROOT}/verl" || exit 1
"${V}/bin/pip" install -q --index-url "${INDEX}" ray[default] hydra-core tensordict codetiming dill pandas peft torchdata pylatexenc accelerate pyarrow sympy orjson datasets 2>&1 | tail -2
"${V}/bin/pip" install -q --index-url "${INDEX}" --no-deps -e "${REPO}" 2>/dev/null || true

say "自检"
"${V}/bin/python" - <<'PY' 2>&1 | tee -a "${LOG}"
import torch, vllm
print("torch", torch.__version__, "cuda", torch.version.cuda, "avail", torch.cuda.is_available())
print("vllm", vllm.__version__)
cap = torch.cuda.get_device_capability(0)
print("gpu", torch.cuda.get_device_name(0), f"sm_{cap[0]}{cap[1]}",
      torch.cuda.get_device_properties(0).total_memory // 1024**2, "MiB")
import verl.trainer.main_ppo  # noqa: F401
print("verl.trainer.main_ppo import ok")
PY
say "完成"
