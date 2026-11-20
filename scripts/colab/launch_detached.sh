#!/usr/bin/env bash
# 在 Colab VM 上把一条命令以 setsid 分离启动，并落 pid / rc / done / log 四个文件。
#
# 为什么要这么绕（见 ~/.agents/skills/colab-stable-training/SKILL.md）：
#   - 只跑 `colab ssh -- CMD` 会让 Jupyter 内核 IDLE，27–42 分钟就被回收；
#   - 在前台 exec 里跑则内核 BUSY，但 WebSocket 一断后续 ping 全卡死；
#   - setsid 把进程从会话里摘出去，内核空出来、断连也不杀进程，再配非阻塞心跳即可。
#
# 用法：bash launch_detached.sh <name> "<command>"
#   → /content/logs/<name>.log  标准输出
#   → /content/logs/<name>.rc   退出码（跑完才有）
#   → /content/logs/<name>.done 结束哨兵（keepalive 见到就退出）
set -uo pipefail

NAME=${1:?用法: launch_detached.sh <name> \"<command>\"}
CMD=${2:?缺少要执行的命令}

LOG_DIR=${LOG_DIR:-/content/logs}
mkdir -p "$LOG_DIR"
PID_FILE="${LOG_DIR}/${NAME}.pid"
LOG_FILE="${LOG_DIR}/${NAME}.log"
RC_FILE="${LOG_DIR}/${NAME}.rc"
DONE_FILE="${LOG_DIR}/${NAME}.done"

if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "[launch] ${NAME} 已在运行 (PID=$(cat "$PID_FILE"))，不重复启动"
  exit 0
fi

rm -f "$RC_FILE" "$DONE_FILE"
# 注意：不要用 pgrep/pkill -f 检查存活——远程命令串本身就含关键字，会匹配到自己。
setsid bash -c "${CMD} > '${LOG_FILE}' 2>&1; echo \$? > '${RC_FILE}'; touch '${DONE_FILE}'" \
  </dev/null >/dev/null 2>&1 &
echo $! > "$PID_FILE"

sleep 2
if kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "[launch] ${NAME} 已启动 PID=$(cat "$PID_FILE")，日志 ${LOG_FILE}"
else
  echo "[launch] !! ${NAME} 启动后立即退出，检查 ${LOG_FILE}" >&2
  exit 1
fi
