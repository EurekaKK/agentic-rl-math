#!/usr/bin/env bash
# S1.5 prompt 消融（阶段 3.5 第二步）：只改 system prompt，不训练、不改数据。
#
# 依据：S1 已证明同一份 step140 权重，拿掉工具后 GSM8K +11.0、MATH +13.8（详见 notes/day34.md §11）。
# 差距在**格式**而不在能力，所以先用最便宜的手段定位「格式的哪一部分压掉了建模」。
#
# 三个变体（定义在 src/agentic_rl/prompts.py 的 TOOL_PROMPT_VARIANTS）：
#   default    = 主实验口径，不重跑（基线 GSM8K 67.2% / MATH 52.4%）
#   plan_first = 要求先写「已知 / 所求 / 算式顺序」，再决定调不调工具
#   selective  = plan_first + 「一两步小算术不值得调工具」
#
# 判读：plan_first 若显著把基线拉起来 → 病根是「没先建模就抢跑写代码」；
#       selective 比 plan_first 再高 → 额外说明「过度调用」也在吃分。
#
# 用法：setsid bash scripts/colab/run_s15.sh >/dev/null 2>&1 &
set -uo pipefail

ROOT=${ROOT:-/content/agentic_rl}
RES=${RES:-/content/results}
LOG=${LOG:-/content/logs/s15.log}
DONE=${DONE:-/content/logs/s15.done}
CKPT=${CKPT:-global_step_140}
BASE_GSM8K=${BASE_GSM8K:-0.672}
BASE_MATH=${BASE_MATH:-0.524}

mkdir -p "$(dirname "$DONE")" "$RES"
rm -f "$DONE"
cd "$ROOT" || { echo "找不到 $ROOT"; exit 1; }
: >"$LOG"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

run_arm() {  # $1 variant  $2 dataset
  local v=$1 ds=$2
  log "▶ ${v} / ${ds}"
  if PROMPT_VARIANT="$v" bash scripts/colab/eval_colab.sh tool "$ds" "$CKPT" 2>&1 | tee -a "$LOG"; then
    log "✔ ${v} / ${ds}"
  else
    log "✘ ${v} / ${ds}（继续下一步）"
  fi
}

acc_of() {  # $1 = 结果前缀（不含 .log）
  local f="${RES}/$1.log"
  [ -f "$f" ] || { echo "MISSING"; return; }
  grep -o 'acc=[0-9.]*%' "$f" | tail -1 | tr -d 'acc=%' | awk '{printf "%.4f", $1/100}' || echo MISSING
}

delta() {
  case "$1" in MISSING|"") echo "n/a" ;; *) awk -v a="$1" -v b="$2" 'BEGIN{printf "%+.1f 点", (a-b)*100}' ;; esac
}

log "===== S1.5 开始（checkpoint=${CKPT}）====="
for v in plan_first selective; do
  for ds in gsm8k math; do
    run_arm "$v" "$ds"
  done
done

{
  echo "S1.5 prompt 消融判读表（$(date '+%Y-%m-%d %H:%M:%S')）"
  echo "checkpoint: ${CKPT}；基线 = default 变体（Day 33：GSM8K ${BASE_GSM8K} / MATH ${BASE_MATH}）"
  echo
  for v in plan_first selective; do
    G=$(acc_of "tool_gsm8k_${CKPT}_${v}")
    M=$(acc_of "tool_math_${CKPT}_${v}")
    echo "[${v}]  GSM8K ${G}  (Δ $(delta "$G" "$BASE_GSM8K"))   MATH ${M}  (Δ $(delta "$M" "$BASE_MATH"))"
  done
  echo
  echo "读法：plan_first 涨 → 病根是「没先建模就抢跑写代码」；"
  echo "     selective 比 plan_first 再涨 → 过度调用也在吃分；两者都不动 → 去 S2/S3 改权重。"
} | tee -a "$LOG" | tee "${RES}/s15_verdict.txt"

log "===== S1.5 结束 ====="
touch "$DONE"
