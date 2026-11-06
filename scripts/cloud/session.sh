#!/usr/bin/env bash
# 一次 16 小时会话的总入口：setup → baselines → GRPO 训练。
#
#   bash scripts/cloud/session.sh
#
# 时间表（16h 块，¥8/h × 16 = ¥128）：
#   0:00–0:10  检查环境（盘保留的话大部分步骤秒过）
#   0:10–0:45  baseline 0：GSM8K test 全量 + MATH-500
#   0:45–1:10  baseline 1：先 20 题验证工具调用率，再跑全量（调用率为 0 会主动停）
#   1:10–1:50  GRPO 冒烟 20 步，测出 step time
#   1:50–15:15 正式训练（步数按实测 step time 自动算）
#   15:15–16:00 checkpoint 评测、拉结果、确认下一块要用的东西
#
# 注意：关机不退钱，所以脚本里没有任何 shutdown；跑完就在 tmux 里等你去拉结果。
set -euo pipefail

ROOT=${ROOT:-/root}
BLOCK_HOURS=${BLOCK_HOURS:-24}
LOG=${ROOT}/logs/session.log
mkdir -p "${ROOT}/logs"
exec > >(tee -a "${LOG}") 2>&1

START=$(date +%s)
# BLOCK_HOURS 可能是小数（22.5），bash 整数算术不接受，先换算成整分钟
BLOCK_MIN=$(awk -v h="${BLOCK_HOURS}" 'BEGIN{printf "%d", h*60}')
remaining_min() { echo $(( BLOCK_MIN - ($(date +%s) - START) / 60 )); }

echo "==================== 会话开始 $(date '+%F %T')，预算 ${BLOCK_HOURS}h ===================="

echo "---- 阶段 1/3：环境 ----"
bash "${ROOT}/agentic_rl/scripts/cloud/setup.sh"

echo "---- 阶段 2/3：baselines（剩余 $(remaining_min) 分钟）----"
bash "${ROOT}/agentic_rl/scripts/cloud/baselines.sh"

HOURS=$(awk -v m="$(remaining_min)" 'BEGIN{printf "%.2f", (m-90)/60}')
if awk -v h="${HOURS}" 'BEGIN{exit !(h < 1)}'; then
  echo "!! 留给训练的时间不足 1 小时（$(remaining_min) 分钟），先不启动训练"
  exit 1
fi

echo "---- 阶段 3/3：GRPO（留给训练 ${HOURS}h）----"
HOURS="${HOURS}" MAX_STEPS=${MAX_STEPS:-466} bash "${ROOT}/agentic_rl/scripts/cloud/train.sh"

# 训练结束后自动跑 checkpoint sweep（作业在 tmux 里，断线也会执行）
tmux kill-session -t finish 2>/dev/null || true
tmux new-session -d -s finish "bash -c '
  while tmux has-session -t grpo 2>/dev/null; do sleep 120; done
  bash ${ROOT}/agentic_rl/scripts/cloud/eval_sweep.sh
  touch ${ROOT}/logs/finish.done
' > ${ROOT}/logs/finish.log 2>&1"

echo "==================== 会话任务已启动 $(date '+%F %T') ===================="
echo "训练在 tmux grpo，看门狗在 tmux watchdog，收尾（sweep）在 tmux finish"
echo "结果在 ${ROOT}/results，完成后会出现 ${ROOT}/logs/finish.done"
echo "本地：拉 results/*.jsonl 和 sweep.csv；块到期会自动释放，不用手动关机"
