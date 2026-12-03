#!/usr/bin/env bash
# 本地夜间守卫（唯一控制器）：拉产物 → 该关机就关机。
#
#   RUN=grpo_tool_ecost bash scripts/cloud/night_watch.sh
#
# 关机条件（任一）：
#   A. 远端 AUTO_DONE 存在，且本地已拿到 权重 + musttool(200) + gsm8k(1319) → 关机（正常完成）
#   B. 远端日志出现硬错误（OOM / 磁盘满 / 权重损坏 / 90 分钟环境未就绪）→ 关机（需人工）
#   C. 远端 45 分钟没有任何日志更新、也没有任务在跑 → 关机（疑似卡死）
# 所有动作写 results/poweroff.log + macOS 通知。
set -uo pipefail
SSH_HOST=${SSH_HOST:-root@connect.westb.seetacloud.com}
SSH_PORT=${SSH_PORT:-38754}
SSH_KEY=${SSH_KEY:-$HOME/.ssh/id_ed25519}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
RUN=${RUN:-grpo_tool_ecost}
STEPS=${STEPS:-20}
OUT="${REPO}/results/${RUN}"
LOG="${REPO}/results/poweroff.log"
mkdir -p "${OUT}/hf"
SSH_OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -i ${SSH_KEY} -o IdentitiesOnly=yes -o ConnectTimeout=15 -p ${SSH_PORT}"
say() { printf '== [%s] %s\n' "$(date '+%m-%d %H:%M:%S')" "$*" | tee -a "${LOG}"; }
notify() { osascript -e "display notification \"$1\" with title \"pi · 夜间守卫\" sound name \"Glass\"" 2>/dev/null || true; }
ssh_rt() { ssh ${SSH_OPTS} "${SSH_HOST}" "$1" 2>/dev/null; }

poweroff() { # $1=原因
  # 通过 Orca 内置浏览器点 AutoDL 控制台的「关机」按钮（用户要求：不要用 SSH 关机）。
  # SSH 的 shutdown 在容器里不一定真能停机，而控制台按钮走平台自己的流程。
  say "关机：$1"
  notify "$1，正在通过控制台点关机"
  if bash "${REPO}/scripts/cloud/click_poweroff.sh" >> "${LOG}" 2>&1; then
    say "控制台已确认关机"; notify "机器已关机（$1）"
  else
    say "!! 控制台点关机失败，请手动在 AutoDL 控制台关机"
    notify "自动关机失败，请手动在控制台关机"
  fi
  exit 0
}

say "夜间守卫启动：RUN=${RUN} STEPS=${STEPS}"
LAST_REMOTE_SIG=""; STALL=0
for _ in $(seq 1 200); do
  # --- 拉产物（幂等，小文件每次都拉）---
  rsync -az --timeout=120 -e "ssh ${SSH_OPTS}" \
    "${SSH_HOST}:/root/autodl-tmp/results/" "${OUT}/remote_results/" >/dev/null 2>&1 || true
  for f in musttool_default.jsonl gsm8k_full.jsonl; do
    [ -f "${OUT}/remote_results/${f}" ] && cp -f "${OUT}/remote_results/${f}" "${OUT}/${f}" 2>/dev/null || true
  done

  # --- 权重（只要一次，慢但必须）---
  if [ ! -f "${OUT}/hf/global_step_${STEPS}/model.safetensors" ]; then
    rsync -az --partial --timeout=1800 -e "ssh ${SSH_OPTS}" \
      "${SSH_HOST}:/root/autodl-tmp/results/hf_${RUN}/global_step_${STEPS}/" \
      "${OUT}/hf/global_step_${STEPS}/" >/dev/null 2>&1 || true
  fi

  m=$(grep -c . "${OUT}/musttool_default.jsonl" 2>/dev/null || echo 0)
  g=$(grep -c . "${OUT}/gsm8k_full.jsonl" 2>/dev/null || echo 0)
  ck=0; [ -f "${OUT}/hf/global_step_${STEPS}/model.safetensors" ] && ck=1
  done_marker=$(ssh_rt "test -f /root/autodl-tmp/logs/AUTO_DONE && echo YES")

  # A. 正常完成
  if [ "${done_marker}" = "YES" ] && [ "${ck}" = "1" ] && [ "${m}" = "200" ] && [ "${g}" = "1319" ]; then
    poweroff "实验完成（权重+两格明细已在本地）"
  fi

  # B. 硬错误
  if ssh_rt "grep -qiE 'CUDA out of memory|No space left|deserializing|环境 90 分钟没就绪' /root/autodl-tmp/logs/*.log 2>/dev/null && echo BAD" | grep -q BAD; then
    poweroff "远端出现硬错误，需人工判断"
  fi

  # C. 长时间无活动
  SIG=$(ssh_rt "cat /root/autodl-tmp/logs/*.log 2>/dev/null | wc -c; pgrep -cf 'main_ppo|pip install|uv pip|eval_react|auto_ecost|setup_env'")
  if [ -n "${SIG}" ]; then
    if [ "${SIG}" = "${LAST_REMOTE_SIG}" ]; then STALL=$((STALL + 1)); else STALL=0; fi
    LAST_REMOTE_SIG="${SIG}"
    [ "${STALL}" -ge 9 ] && poweroff "45 分钟无任何活动，疑似卡死"   # 9 × 5 分钟
  else
    say "远端不可达（可能已关机），退出"; exit 0
  fi

  say "状态：ckpt=${ck} musttool=${m} gsm8k=${g} done=${done_marker:-no} 停滞=${STALL}"
  sleep 300
done
say "守护超时退出"
