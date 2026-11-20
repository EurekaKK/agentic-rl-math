#!/usr/bin/env bash
# S1.8 补齐 2×2 的最后一格：干净 CoT 提示词（完全不提工具）+ 照常注入 schema。
#
# 已有三格（同一份 global_step_140 权重）：
#   cot_first + schema   GSM8K 77.5 / MATH 56.6
#   cot_first + 无schema GSM8K 78.9 / MATH 61.8
#   纯CoT     + 无schema GSM8K 78.2 / MATH 66.2
# 这一格补上：
#   plain(COT prompt) + schema
#
# 判读：
#   MATH 落到 ~52（ReAct 水平）→ schema 单独就能解释全部损耗，两格不独立
#   MATH 仍在 61–65       → 提示词文字与 schema 各自独立起作用，损耗是相加的
set -uo pipefail
ROOT=${ROOT:-/content/agentic_rl}; RES=${RES:-/content/results}
LOG=${LOG:-/content/logs/s18.log}; DONE=${DONE:-/content/logs/s18.done}
CKPT=${CKPT:-global_step_140}
mkdir -p "$(dirname "$DONE")" "$RES"; rm -f "$DONE"; cd "$ROOT" || exit 1; : >"$LOG"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }
run_one() {
  local ds=$1
  log "▶ plain+schema / ${ds}"
  if PROMPT_VARIANT=plain MAX_TOKENS=2048 MAX_MODEL_LEN=8192 \
     bash scripts/colab/eval_colab.sh tool "$ds" "$CKPT" 2>&1 | tee -a "$LOG"; then
    log "✔ plain+schema / ${ds}"
  else log "✘ plain+schema / ${ds}"; fi
}
acc_of() { local f="${RES}/$1.log"; [ -f "$f" ] || { echo MISSING; return; }
  grep -o 'acc=[0-9.]*%' "$f" | tail -1 | tr -d 'acc=%' | awk '{printf "%.4f", $1/100}'; }

log "===== S1.8 开始（checkpoint=${CKPT}）====="
run_one gsm8k
run_one math
G=$(acc_of "tool_gsm8k_${CKPT}_tok2048_plain"); M=$(acc_of "tool_math_${CKPT}_tok2048_plain")
{
  echo "S1.8 2×2 补齐（$(date '+%Y-%m-%d %H:%M:%S')）"
  echo
  echo "                  | 有 schema        | 无 schema"
  echo "  cot_first 文字  | 77.5 / 56.6      | 78.9 / 61.8"
  echo "  干净 CoT 文字   | ${G} / ${M}  | 78.2 / 66.2"
  echo
  echo "读法：干净CoT+有schema 若接近 52 → schema 是唯一主犯；若接近 62 → 文字与 schema 各占一份。"
} | tee -a "$LOG" | tee "${RES}/s18_verdict.txt"
log "===== S1.8 结束 ====="
touch "$DONE"
