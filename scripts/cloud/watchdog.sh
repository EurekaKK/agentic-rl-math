#!/usr/bin/env bash
# 训练看门狗：进程挂了就用 resume_mode=auto 续跑；NaN 就停下等人。
#
#   bash watchdog.sh <run_log> <tmux_session> <命令...>
#
# 不关机：实例按时长预付，关机不退钱。
set -u

RUN_LOG=$1
SESSION=$2
shift 2
MAX_RESTARTS=${MAX_RESTARTS:-3}
restarts=0

while true; do
  sleep 60
  if grep -qiE "pg_loss: *(nan|inf)" "${RUN_LOG}"; then
    echo "[watchdog $(date '+%T')] 检测到 NaN，停止自动重启，等人处理" >> "${RUN_LOG}"
    break
  fi
  if ! tmux has-session -t "${SESSION}" 2>/dev/null; then
    if grep -q "^EXIT=0" "${RUN_LOG}"; then
      echo "[watchdog $(date '+%T')] 训练正常结束" >> "${RUN_LOG}"
      break
    fi
    if [ "${restarts}" -ge "${MAX_RESTARTS}" ]; then
      echo "[watchdog $(date '+%T')] 已重启 ${restarts} 次，放弃" >> "${RUN_LOG}"
      break
    fi
    restarts=$((restarts + 1))
    echo "[watchdog $(date '+%T')] 进程退出，第 ${restarts} 次重启（resume）" >> "${RUN_LOG}"
    tmux new-session -d -s "${SESSION}" "$* >> ${RUN_LOG} 2>&1; echo EXIT=\$? >> ${RUN_LOG}"
  fi
done
