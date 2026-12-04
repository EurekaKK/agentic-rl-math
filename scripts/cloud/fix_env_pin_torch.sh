#!/usr/bin/env bash
# 把 torch 钉回 2.11.0+cu130 并验证 vllm/verl 能导入（2026-12-04 的翻车修复）。
#
# 为什么会翻：用 uv 装 vllm 的 67 个依赖时，某个依赖把 torch 拉到了 2.15.0+cu132，
# 而 vllm 0.24 的二进制是对着 torch 2.11.0 编译的 → import 直接崩（SSH 连接被远端关闭）。
# 修法：用本地缓存的 wheel 强制降级 torch，然后**逐个验证**导入，任何一步失败就停。
set -uo pipefail
ROOT=${ROOT:-/root/autodl-tmp}
V=${V:-${ROOT}/venv}
WHEEL=${ROOT}/wheels/torch-2.11.0+cu130-cp312-cp312-manylinux_2_28_x86_64.whl
LOG=${ROOT}/logs/fix_env.log
say() { echo "== [$(date '+%H:%M:%S')] $*" | tee -a "${LOG}"; }

[ -f "${WHEEL}" ] || { say "缺本地 torch wheel：${WHEEL}"; exit 1; }
say "强制降级 torch 到 2.11.0+cu130（--no-deps，不碰其它包）"
"${V}/bin/pip" install -q --no-deps --force-reinstall "${WHEEL}" 2>&1 | tail -2
say "torch: $("${V}/bin/python" -c 'import torch;print(torch.__version__, torch.version.cuda)' 2>&1 | tail -1)"

say "验证 import（每步 120s 超时，崩了立刻退出）"
for mod in "torch" "vllm" "transformers" "verl.trainer.main_ppo" "agentic_rl"; do
  printf '  %-26s ' "${mod}"
  if timeout 120 "${V}/bin/python" -c "import ${mod}" >>"${LOG}" 2>&1; then echo OK; else echo FAIL; say "!! import ${mod} 失败，看 ${LOG}"; exit 1; fi
done
say "环境自检通过"
