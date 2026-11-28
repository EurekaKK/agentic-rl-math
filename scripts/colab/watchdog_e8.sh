#!/usr/bin/env bash
# E8 watchdog：由 Orca automation（每 10 分钟唤醒 pi agent）调用一次，确保「监控 + 收尾评测」一直活着。
#
#   bash scripts/colab/watchdog_e8.sh
#
# 判断逻辑（幂等）：
#   - SUMMARY.md 已存在 → 全部做完，什么都不做（automation 靠 precheck 自动跳过）
#   - monitor_train 在跑 → 监控正常，只补一次 after_e8 的「训练是否结束」检查
#   - 否则 → 把 monitor 和 after_e8 都拉起来
# 为什么要两个进程：monitor 负责每 10 步合并并拉回权重；after_e8 负责等训练结束再评测。
set -uo pipefail

REPO=/Users/eureka/codes/llm
RUNTIME=${RUNTIME:-runtimes/_A3kXNYDu5KOaDGRF-CvZG3Smj_hc_shvyuIQIAIAEo.}
RUN=${RUN:-grpo_tool_e8c}
STEPS=${STEPS:-100}
OUT="${REPO}/results/${RUN}"
LOG=/tmp/e8_watchdog.log

mkdir -p "${OUT}"
# 防抖：同一秒被叫两次（手动 run + 定时触发）时只让一个进来
LOCK=/tmp/e8_watchdog.lock
if ! mkdir "${LOCK}" 2>/dev/null; then
  owner_age=$(( $(date +%s) - $(stat -f %m "${LOCK}" 2>/dev/null || echo 0) ))
  if [ "${owner_age}" -lt 120 ]; then
    echo "== [$(date '+%m-%d %H:%M:%S')] 另一个 watchdog 正在跑（${owner_age}s），跳过" >>"${LOG}"
    exit 0
  fi
  rm -rf "${LOCK}"; mkdir "${LOCK}" 2>/dev/null || exit 0
fi
trap 'rmdir "${LOCK}" 2>/dev/null' EXIT

printf '== [%s] watchdog 唤醒\n' "$(date '+%m-%d %H:%M:%S')" >>"${LOG}"

if [ -f "${OUT}/SUMMARY.md" ]; then
  echo "已完成（SUMMARY.md 存在），watchdog 无事可做" >>"${LOG}"
  exit 0
fi

# 1. 监控进程（每 10 步合并 + 拉回）
if ! pgrep -f "monitor_train.sh ${RUNTIME}" >/dev/null 2>&1; then
  echo "重启 monitor_train" >>"${LOG}"
  RUNTIME="${RUNTIME}" nohup python3 /tmp/launch_detached.py \
    bash "${REPO}/scripts/colab/monitor_train.sh" "${RUNTIME}" "${RUN}" 180 >>"${OUT}/monitor.log" 2>&1 < /dev/null &
fi

# 2. 收尾流水线（训练结束时才真正干活）
if ! pgrep -f "after_e8.sh" >/dev/null 2>&1; then
  echo "启动 after_e8" >>"${LOG}"
  RUNTIME="${RUNTIME}" RUN="${RUN}" STEPS="${STEPS}" nohup python3 /tmp/launch_detached.py \
    bash "${REPO}/scripts/colab/after_e8.sh" >>"${OUT}/after_e8.log" 2>&1 < /dev/null &
fi

exit 0
