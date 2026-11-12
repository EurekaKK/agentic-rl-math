#!/usr/bin/env bash
# Day 31 完整会话：环境 → 冒烟 → baseline 1 → 正式训练 → 自动评测。
#
#   bash scripts/cloud/day31_session.sh
#   SKIP_BASELINE=1 bash scripts/cloud/day31_session.sh   # 时间紧时先跳过重跑
#
# 盘保留的环境 setup 会秒过（torch/vllm/verl 能 import 就不装）。
set -euo pipefail

ROOT=${ROOT:-/root}
LOG=${ROOT}/logs/session_day31.log
mkdir -p "${ROOT}/logs"
exec > >(tee -a "${LOG}") 2>&1

echo "==================== Day 31 会话 $(date '+%F %T') ===================="

echo "---- 1/4 环境 ----"
bash "${ROOT}/agentic_rl/scripts/cloud/setup.sh"

echo "---- 2/4 冒烟 ----"
bash "${ROOT}/agentic_rl/scripts/cloud/day31.sh"

if [ "${SKIP_BASELINE:-0}" = "1" ]; then
  echo "---- 3/4 跳过 baseline 1（SKIP_BASELINE=1）----"
else
  echo "---- 3/4 baseline 1 全量 ----"
  bash "${ROOT}/agentic_rl/scripts/cloud/baseline1.sh"
fi

echo "---- 4/4 正式训练 ----"
STEPS=${STEPS:-300} bash "${ROOT}/agentic_rl/scripts/cloud/train_tool.sh"

tmux kill-session -t finish_tool 2>/dev/null || true
tmux new-session -d -s finish_tool \
  "bash ${ROOT}/agentic_rl/scripts/cloud/finish_tool.sh >> ${ROOT}/logs/finish_tool.log 2>&1"

echo "==================== 会话任务已启动 $(date '+%F %T') ===================="
echo "训练 tmux grpo_tool，看门狗 grpo_tool_watchdog，收尾 finish_tool"
echo "完成后出现 ${ROOT}/logs/finish_tool.done"
