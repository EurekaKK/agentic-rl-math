#!/usr/bin/env bash
# S1.7 schema 隔离实验：同一段 cot_first 文字，但不往 chat template 传 tools=。
#
# 依据（notes/day34.md §14）：cot_first 把 GSM8K 的损耗压到 0.7 点，但 MATH 即使 0 次调用
# 仍比纯 CoT 低 7.0 点，且单轮放到 4096 反而更差 → 不是长度问题，怀疑是「schema 在场」。
# 这个实验只动一个变量：schema 有没有注入。系统提示词、解析器、执行链路全部不变，
# 所以模型依然可以凭 <tool_call> 文本标签调用工具。
#
# 判读：
#   MATH 从 56.6 回到 ~63%+ → schema 是凶手，S3 要教的是「无视 schema、照常长推理」
#   MATH 不动 → schema 无关，7 点损耗来自权重本身，只能 S3 改权重
set -uo pipefail

ROOT=${ROOT:-/content/agentic_rl}
RES=${RES:-/content/results}
LOG=${LOG:-/content/logs/s17.log}
DONE=${DONE:-/content/logs/s17.done}
CKPT=${CKPT:-global_step_140}
CEIL_MATH=${CEIL_MATH:-0.662}
BASE_MATH=${BASE_MATH:-0.524}
COT_MATH=${COT_MATH:-0.566}

mkdir -p "$(dirname "$DONE")" "$RES"
rm -f "$DONE"
cd "$ROOT" || { echo "找不到 $ROOT"; exit 1; }
: >"$LOG"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

run_one() {
  local ds=$1
  log "▶ no-schema / ${ds}"
  if PROMPT_VARIANT=cot_first TOOL_SCHEMA=off MAX_TOKENS=2048 MAX_MODEL_LEN=8192 \
     bash scripts/colab/eval_colab.sh tool "$ds" "$CKPT" 2>&1 | tee -a "$LOG"; then
    log "✔ no-schema / ${ds}"
  else
    log "✘ no-schema / ${ds}"
  fi
}

acc_of() {
  local f="${RES}/$1.log"
  [ -f "$f" ] || { echo "MISSING"; return; }
  grep -o 'acc=[0-9.]*%' "$f" | tail -1 | tr -d 'acc=%' | awk '{printf "%.4f", $1/100}' || echo MISSING
}
delta() { case "$1" in MISSING|"") echo "n/a" ;; *) awk -v a="$1" -v b="$2" 'BEGIN{printf "%+.1f 点", (a-b)*100}' ;; esac; }

log "===== S1.7 开始（checkpoint=${CKPT}）====="
run_one gsm8k
run_one math

G=$(acc_of "tool_gsm8k_${CKPT}_tok2048_cot_first_noschema")
M=$(acc_of "tool_math_${CKPT}_tok2048_cot_first_noschema")

{
  echo "S1.7 schema 隔离判读表（$(date '+%Y-%m-%d %H:%M:%S')）"
  echo "checkpoint: ${CKPT}；变体 cot_first + 不注入 tools="
  echo
  echo "GSM8K  cot_first ${COT_GSM8K:-0.775}  |  no-schema ${G}  (Δ $(delta "$G" "${COT_GSM8K:-0.775}"))"
  echo "MATH   cot_first ${COT_MATH}  |  no-schema ${M}  (Δ $(delta "$M" "$COT_MATH"))"
  echo "       纯 CoT 天花板 ${CEIL_MATH}（差 $(delta "$M" "$CEIL_MATH")）"
  echo
  echo "读法：MATH 回到 63%+ → schema 是凶手；不动 → 损耗来自权重，只能 S3。"
} | tee -a "$LOG" | tee "${RES}/s17_verdict.txt"

log "===== S1.7 结束 ====="
touch "$DONE"
