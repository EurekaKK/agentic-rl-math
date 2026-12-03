#!/usr/bin/env bash
# 实验跑完（或卡住需要人介入）→ 自动关机，省钱。
#
#   RUNTIME_HOST=... PORT=... bash scripts/cloud/guard_poweroff.sh            # 常驻守候
#   bash scripts/cloud/guard_poweroff.sh --poweroff-now                       # 立刻关
#
# 设计（2026-12-03 用户要求：跑完关机；半夜卡住没人管也要关）：
#   1. 主判据：本地已拿到「最终权重 + 两格评测明细」→ 关机
#   2. 兜底判据：远端训练日志 30 分钟没有新进度、且没有在跑的任务 → 关机（并写原因）
#   3. 明确的阻塞（OOM / 下载失败 / 需要登录）→ 立刻关机（并写原因）
# 每次动作都写进 results/poweroff.log，并弹一条 macOS 通知。
set -uo pipefail

SSH_HOST=${SSH_HOST:-root@connect.westb.seetacloud.com}
SSH_PORT=${SSH_PORT:-38754}
SSH_KEY=${SSH_KEY:-$HOME/.ssh/id_ed25519}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
RUN=${RUN:-grpo_tool_ecost}
STEPS=${STEPS:-20}
OUT="${REPO}/results/${RUN}"
LOG="${REPO}/results/poweroff.log"
mkdir -p "$(dirname "${LOG}")"

ssh_rt() { ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -i "${SSH_KEY}" -o IdentitiesOnly=yes -o ConnectTimeout=15 -p "${SSH_PORT}" "${SSH_HOST}" "$1" 2>/dev/null; }
say() { printf '== [%s] %s\n' "$(date '+%m-%d %H:%M:%S')" "$*" | tee -a "${LOG}"; }
notify() { osascript -e "display notification \"$1\" with title \"pi · 关机\" sound name \"Glass\"" 2>/dev/null || true; }

poweroff_now() { # $1=原因
  say "关机：$1"
  ssh_rt "sync; nohup shutdown -h now >/dev/null 2>&1 || poweroff" >/dev/null 2>&1 || true
  sleep 20
  if ssh_rt "echo alive" | grep -q alive; then
    say "!! shutdown 没能生效，需要人工在 AutoDL 控制台点关机"
    notify "自动关机失败，请在控制台手动关机"
  else
    say "已关机（SSH 已不可达）"
    notify "机器已关机（$1）"
  fi
  exit 0
}

if [ "${1:-}" = "--poweroff-now" ]; then
  poweroff_now "人工触发"
fi

say "守候开始：RUN=${RUN} STEPS=${STEPS}（每 5 分钟检查一次）"
LAST_SIG=""
STALL_COUNT=0
for _ in $(seq 1 200); do
  sleep 300

  # 1) 完成判据
  have_ckpt=0; [ -f "${OUT}/hf/global_step_${STEPS}/model.safetensors" ] && have_ckpt=1
  have_eval=$(ls "${OUT}"/*.jsonl 2>/dev/null | wc -l | tr -d ' ')
  if [ "${have_ckpt}" = "1" ] && [ "${have_eval}" -ge 2 ]; then
    # 明细也要拉全：musttool 200 + gsm8k 1319
    m=$(grep -c . "${OUT}/musttool_default.jsonl" 2>/dev/null || echo 0)
    g=$(grep -c . "${OUT}/gsm8k_full.jsonl" 2>/dev/null || echo 0)
    if [ "${m}" = "200" ] && [ "${g}" = "1319" ]; then
      poweroff_now "实验完成（权重+两格明细已回本地）"
    fi
  fi

  # 2) 阻塞判据（远端日志里的硬错误）
  if ssh_rt "grep -qiE 'CUDA out of memory|No space left|error while deserializing' /root/autodl-tmp/logs/*.log 2>/dev/null" | grep -q 1; then
    poweroff_now "远端日志出现硬错误（OOM/磁盘/权重损坏），需人工判断"
  fi

  # 3) 停滞判据：训练日志 30 分钟没变化且没有 pip/训练进程
  SIG=$(ssh_rt "ls -l --time-style=+%s /root/autodl-tmp/logs/*.log 2>/dev/null | awk '{print \$6}' | sort -n | tail -1; pgrep -cf 'main_ppo|pip install|sft_tool|eval_react'")
  if [ -n "${SIG}" ]; then
    now=$(date +%s)
    last=$(echo "${SIG}" | head -1)
    procs=$(echo "${SIG}" | tail -1)
    if [ "${SIG}" = "${LAST_SIG}" ] && [ "${procs:-0}" = "0" ]; then
      STALL_COUNT=$((STALL_COUNT + 1))
    else
      STALL_COUNT=0
    fi
    LAST_SIG="${SIG}"
    if [ "${STALL_COUNT}" -ge 6 ]; then    # 6 × 5 分钟 = 30 分钟
      poweroff_now "30 分钟无进度且无任务在跑（疑似卡住，需人工判断）"
    fi
  else
    # SSH 都不通了：可能已关机或网络断了
    say "远端不可达（可能已关机）"
    exit 0
  fi
  say "守候中：ckpt=${have_ckpt} 明细=${have_eval} 停滞计数=${STALL_COUNT}"
done
say "守候超时退出（未触发关机）"
