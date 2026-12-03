#!/usr/bin/env bash
# 在租来的机器上装出「我们验证过的那套栈」：torch 2.11.0+cu130 + vllm 0.24.0 + verl 0.9.1。
#
#   tmux new -d -s env 'ROOT=/root/autodl-tmp bash scripts/cloud/setup_env_v2.sh > /root/autodl-tmp/logs/env.log 2>&1'
#
# 为什么不复用镜像自带的 torch：vllm 0.24 的 wheel 精确 pin `torch==2.11.0`，而镜像里是 2.12.1；
# vllm 各版本对 torch 的 pin 是硬绑定（0.26→2.11、0.31→2.13、0.34→2.14），没有配 2.12 的版本。
# 硬把 vllm 装到 2.12 上会因 C++ ABI 不匹配 import 失败。所以装一份自己的 torch。
set -uo pipefail
ROOT=${ROOT:-/root/autodl-tmp}
REPO=${REPO:-${ROOT}/agentic_rl}
V=${V:-${ROOT}/venv}
INDEX=${INDEX:-https://mirrors.aliyun.com/pypi/simple/}
TORCH_INDEX=${TORCH_INDEX:-https://mirrors.aliyun.com/pytorch-wheels/cu130/}
TORCH_WHEEL=torch-2.11.0%2Bcu130-cp312-cp312-manylinux_2_28_x86_64.whl
TORCH_FILE=${ROOT}/wheels/torch-2.11.0+cu130-cp312-cp312-manylinux_2_28_x86_64.whl
VLLM_VER=${VLLM_VER:-0.24.0}
LOG=${ROOT}/logs/env.log
mkdir -p "${ROOT}/logs" "${ROOT}/wheels"
say() { echo "== [$(date '+%H:%M:%S')] $*" | tee -a "${LOG}"; }
say "开始；GPU=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"

# 1) venv（用镜像的 conda python 3.12；--system-site-packages 让 numpy 等基础包可复用）
if [ ! -x "${V}/bin/python" ]; then
  P=/root/miniconda3/bin/python
  [ -x "${P}" ] || P=$(command -v python3)
  "${P}" -m venv --system-site-packages "${V}" || { say "venv 失败"; exit 1; }
fi
export PATH="${V}/bin:${PATH}"
say "python：$(${V}/bin/python -V)"

# 2) torch：aria2c 多线程下 wheel（506MB），校验大小后本地安装
if ! "${V}/bin/python" -c "import torch,sys;sys.exit(0 if torch.__version__.startswith('2.11.0') else 1)" 2>/dev/null; then
  WANT=$(curl -sIL --max-time 60 "${TORCH_INDEX}${TORCH_WHEEL}" | tr -d '\r' | awk 'tolower($1)=="content-length:"{v=$2} END{print v+0}')
  HAVE=$( [ -f "${TORCH_FILE}" ] && stat -c %s "${TORCH_FILE}" || echo 0 )
  say "torch wheel：期望 ${WANT} bytes，现有 ${HAVE}"
  if [ "${HAVE}" != "${WANT}" ] || [ "${WANT}" -lt 100000000 ]; then
    # 这个容器里 aria2c 直接报错（多线程建连失败），改用 curl 断点续传 + 重试：
    # 慢一点但不会白等，断了重跑会从断点继续。
    for attempt in $(seq 1 30); do
      have_now=$( [ -f "${TORCH_FILE}" ] && stat -c %s "${TORCH_FILE}" || echo 0 )
      [ "${have_now}" = "${WANT}" ] && break
      say "  curl 第 ${attempt} 次（已有 $(awk -v b="${have_now}" 'BEGIN{printf "%.0f", b/1048576}') MiB / $(awk -v b="${WANT}" 'BEGIN{printf "%.0f", b/1048576}') MiB）"
      curl -sS -L -C - --retry 5 --retry-delay 3 --connect-timeout 20 --max-time 1800 \
        -o "${TORCH_FILE}" "${TORCH_INDEX}${TORCH_WHEEL}" 2>&1 | tail -2
    done
  fi
  HAVE=$(stat -c %s "${TORCH_FILE}")
  [ "${HAVE}" = "${WANT}" ] || { say "torch wheel 大小不符（${HAVE} != ${WANT}）"; exit 1; }
  say "安装 torch（本地文件）"
  "${V}/bin/pip" install -q --index-url "${INDEX}" "${TORCH_FILE}" || exit 1
fi
say "torch $(${V}/bin/python -c 'import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available())')"

# 3) vllm：--no-deps 装，然后把除 torch/torchaudio/torchvision 之外的依赖补齐
if ! "${V}/bin/python" -c "import vllm" 2>/dev/null; then
  say "安装 vllm ${VLLM_VER}（--no-deps，避免它把我们装的 torch 换掉）"
  "${V}/bin/pip" install -q --index-url "${INDEX}" --no-deps "vllm==${VLLM_VER}" || exit 1
  REQS=$("${V}/bin/pip" show vllm | awk -F': ' '/^Requires:/{print $2}' | tr ',' '\n' \
         | sed 's/^ *//;s/ *$//' | grep -vE '^(torch|torchaudio|torchvision)([=<>!].*)?$' | tr '\n' ' ')
  say "补装 vllm 依赖（跳过 torch 系）：$(echo "${REQS}" | wc -w) 个"
  "${V}/bin/pip" install -q --index-url "${INDEX}" ${REQS} || say "!! 有依赖装失败，继续"
fi

# 4) verl + 训练依赖
if [ ! -d "${ROOT}/verl" ]; then
  say "下载 verl v0.9.1"
  mkdir -p "${ROOT}/verl_src"
  curl -sL --retry 3 -m 300 -o "${ROOT}/verl_src/verl.tgz" \
    https://codeload.github.com/volcengine/verl/tar.gz/refs/tags/v0.9.1 || { say "verl 下载失败"; exit 1; }
  tar -xzf "${ROOT}/verl_src/verl.tgz" -C "${ROOT}/verl_src"
  mv "${ROOT}/verl_src/verl-0.9.1" "${ROOT}/verl"
fi
"${V}/bin/pip" install -q --index-url "${INDEX}" --no-deps -e "${ROOT}/verl" || exit 1
"${V}/bin/pip" install -q --index-url "${INDEX}" \
  "ray[default]" hydra-core tensordict codetiming dill pandas peft torchdata \
  pylatexenc accelerate pyarrow sympy orjson datasets 2>&1 | tail -2
"${V}/bin/pip" install -q --index-url "${INDEX}" --no-deps -e "${REPO}" || true

# 5) 自检
say "自检"
"${V}/bin/python" - <<'PY' 2>&1 | tee -a "${LOG}"
import torch, vllm, sys
print("torch", torch.__version__, "cuda", torch.version.cuda, "avail", torch.cuda.is_available())
print("vllm", vllm.__version__)
cap = torch.cuda.get_device_capability(0)
print("gpu", torch.cuda.get_device_name(0), f"sm_{cap[0]}{cap[1]}",
      torch.cuda.get_device_properties(0).total_memory // 1024**2, "MiB")
print("import verl.trainer.main_ppo ...", end=" ")
import verl.trainer.main_ppo  # noqa: F401
print("ok")
PY
say "完成"
