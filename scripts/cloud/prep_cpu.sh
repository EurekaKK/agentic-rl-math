#!/usr/bin/env bash
# 无卡模式（CPU）里把环境+数据全部准备好，之后切 GPU 模式只跑训练。
#
#   tmux new -d -s prep 'ROOT=/root/autodl-tmp bash scripts/cloud/prep_cpu.sh > /root/autodl-tmp/logs/prep.log 2>&1'
#
# 能做的：pip/uv 装包、下权重、建 parquet —— 全都不需要 GPU。
# 不能做的：`torch.cuda.is_available()`（无卡模式下必然 False，不代表装错了）、vLLM 的 kernel 自检。
# 关键坑：装 vllm 依赖时一定要把 torch 钉回 2.11.0+cu130（uv 会把它升到 2.15 导致 ABI 崩）。
set -uo pipefail
ROOT=${ROOT:-/root/autodl-tmp}
REPO=${REPO:-${ROOT}/agentic_rl}
V=${V:-${ROOT}/venv}
DATA=${DATA:-${ROOT}/data/processed}
INDEX=${INDEX:-https://mirrors.aliyun.com/pypi/simple/}
WHEEL=${ROOT}/wheels/torch-2.11.0+cu130-cp312-cp312-manylinux_2_28_x86_64.whl
VLLM_VER=${VLLM_VER:-0.24.0}
LOG=${ROOT}/logs/prep.log
say() { echo "== [$(date '+%H:%M:%S')] $*" | tee -a "${LOG}"; }

say "无卡模式准备开始（GPU 应该不可见，正常）"
nvidia-smi >/dev/null 2>&1 && say "!! 检测到 GPU（说明不是无卡模式，注意计费）" || say "确认无 GPU（无卡模式）"

# 1) venv
[ -x "${V}/bin/python" ] || /root/miniconda3/bin/python -m venv --system-site-packages "${V}" || exit 1
say "python: $("${V}/bin/python" -V 2>&1)"

# 2) 依赖（uv 并行）；装完再把 torch 钉回去
if ! "${V}/bin/python" -c "import vllm" 2>/dev/null; then
  say "装 vllm 依赖（uv）"
  "${V}/bin/pip" install -q --index-url "${INDEX}" uv
  REQS=$("${V}/bin/pip" show vllm 2>/dev/null | awk -F': ' '/^Requires:/{print $2}' | tr ',' '\n' | sed 's/^ *//;s/ *$//' | tr '\n' ' ')
  if [ -z "${REQS}" ]; then
    "${V}/bin/uv" pip install --python "${V}/bin/python" --index-url "${INDEX}" --no-deps "vllm==${VLLM_VER}" || exit 1
    REQS=$("${V}/bin/pip" show vllm | awk -F': ' '/^Requires:/{print $2}' | tr ',' '\n' | sed 's/^ *//;s/ *$//' | tr '\n' ' ')
  fi
  "${V}/bin/uv" pip install --python "${V}/bin/python" --index-url "${INDEX}" ${REQS} 2>&1 | tail -3
fi

# 3) 关键：把 torch 钉回 2.11.0+cu130（uv 装依赖时会升到 2.15，vllm 的二进制不认）
say "钉回 torch 2.11.0+cu130"
"${V}/bin/pip" install -q --no-deps --force-reinstall "${WHEEL}" || { say "缺 wheel：${WHEEL}"; exit 1; }

# 3.5) torchvision 必须配 torch：venv 用 --system-site-packages 会继承 conda 里为 torch 2.15
# 编的 torchvision，import 时报 `operator torchvision::nms does not exist`，进而让 transformers 崩。
# torch 2.11 ↔ torchvision 0.26.0（镜像站 cu130 目录里没有 0.26，得从 download.pytorch.org 取）。
TV_WHEEL=torchvision-0.26.0+cu130-cp312-cp312-manylinux_2_28_x86_64.whl
if ! "${V}/bin/python" -c "import torchvision" 2>/dev/null; then
  say "装匹配的 torchvision 0.26.0"
  ( cd "${ROOT}/wheels" && [ -f "${TV_WHEEL}" ] || curl -sSL -O --max-time 600 \
      "https://download.pytorch.org/whl/cu130/torchvision-0.26.0%2Bcu130-cp312-cp312-manylinux_2_28_x86_64.whl" )
  [ -f "${ROOT}/wheels/${TV_WHEEL}" ] || { say "torchvision wheel 没下下来"; exit 1; }
  "${V}/bin/pip" install -q --no-deps --force-reinstall "${ROOT}/wheels/${TV_WHEEL}" || exit 1
fi

# 4) verl
[ -d "${ROOT}/verl" ] || {
  mkdir -p "${ROOT}/verl_src"
  curl -sL --retry 3 -m 300 -o "${ROOT}/verl_src/verl.tgz" https://codeload.github.com/volcengine/verl/tar.gz/refs/tags/v0.9.1
  tar -xzf "${ROOT}/verl_src/verl.tgz" -C "${ROOT}/verl_src" && mv "${ROOT}/verl_src/verl-0.9.1" "${ROOT}/verl"
}
"${V}/bin/pip" install -q --index-url "${INDEX}" --no-deps -e "${ROOT}/verl"
"${V}/bin/pip" install -q --index-url "${INDEX}" ray hydra-core tensordict codetiming dill pandas peft torchdata pylatexenc accelerate pyarrow sympy orjson datasets 2>&1 | tail -2
"${V}/bin/pip" install -q --index-url "${INDEX}" --no-deps -e "${REPO}" 2>/dev/null || true

# 5) 数据（工具版 + mix），纯 CPU 活
cd "${REPO}"
if [ ! -f "${DATA}/mix_train_tool.parquet" ]; then
  say "构建工具数据"
  [ -f "${DATA}/gsm8k_train_tool.parquet" ] || "${V}/bin/python" scripts/build_tool_data.py --dataset all --out-dir "${DATA}" 2>&1 | tail -2
  "${V}/bin/python" scripts/build_mix_data.py --gsm "${DATA}/gsm8k_train_tool.parquet" \
    --math "${DATA}/math_train_tool.parquet" --musttool "${ROOT}/data/datasets/musttool.jsonl" \
    --musttool-repeat 32 --out "${DATA}/mix_train_tool.parquet" 2>&1 | tail -2
fi

# 6) 自检（无卡模式下只验 import，不验 cuda）
say "自检 import"
for mod in torch torchvision vllm transformers verl.trainer.main_ppo agentic_rl; do
  printf '  %-26s ' "${mod}"
  timeout 180 "${V}/bin/python" -c "import ${mod}" >>"${LOG}" 2>&1 && echo OK || { echo FAIL; say "!! ${mod} 导入失败"; exit 1; }
done
"${V}/bin/python" -c "import torch;print('  torch', torch.__version__, 'cuda_build', torch.version.cuda)" | tee -a "${LOG}"
say "无卡准备完成 → 可以切 GPU 模式跑训练了"
echo "PREP_DONE $(date '+%F %T')" > "${ROOT}/logs/PREP_DONE"
