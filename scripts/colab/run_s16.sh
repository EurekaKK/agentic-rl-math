#!/usr/bin/env bash
# S1.6「长 CoT 形态」实验：把推理拉回模型本来的连续解形态，只在算不动的那一步插工具。
#
# 依据（notes/day34.md §13）：配对分析显示同一批题、同一权重下，
# 「工具模式下没调工具」也比纯 CoT 低 GSM8K 4.7 / MATH 9.5 点——说明掉分的主因是
# **ReAct 提示词改变了推理形态**，不是工具执行本身。plan_first/selective 没动这一点，所以 MATH 无反应。
#
# 变体 cot_first：一整段连续解 + 最多两次工具调用 + 拿到数接着写，不重新规划。
# 单轮更长，所以 MAX_TOKENS=2048；多轮累积上下文用 MAX_MODEL_LEN=8192（4096 会崩，见 §12.3）。
#
# 判读基线：default 67.2% / 52.4%；纯 CoT 天花板 78.2% / 66.2%（含 2048 口径）。
set -uo pipefail

ROOT=${ROOT:-/content/agentic_rl}
RES=${RES:-/content/results}
LOG=${LOG:-/content/logs/s16.log}
DONE=${DONE:-/content/logs/s16.done}
CKPT=${CKPT:-global_step_140}
BASE_GSM8K=${BASE_GSM8K:-0.672}
BASE_MATH=${BASE_MATH:-0.524}
CEIL_GSM8K=${CEIL_GSM8K:-0.782}
CEIL_MATH=${CEIL_MATH:-0.662}

mkdir -p "$(dirname "$DONE")" "$RES"
rm -f "$DONE"
cd "$ROOT" || { echo "找不到 $ROOT"; exit 1; }
: >"$LOG"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

run_one() {
  local ds=$1
  log "▶ cot_first / ${ds}"
  if PROMPT_VARIANT=cot_first MAX_TOKENS=2048 MAX_MODEL_LEN=8192 \
     bash scripts/colab/eval_colab.sh tool "$ds" "$CKPT" 2>&1 | tee -a "$LOG"; then
    log "✔ cot_first / ${ds}"
  else
    log "✘ cot_first / ${ds}"
  fi
}

acc_of() {
  local f="${RES}/$1.log"
  [ -f "$f" ] || { echo "MISSING"; return; }
  grep -o 'acc=[0-9.]*%' "$f" | tail -1 | tr -d 'acc=%' | awk '{printf "%.4f", $1/100}' || echo MISSING
}
delta() { case "$1" in MISSING|"") echo "n/a" ;; *) awk -v a="$1" -v b="$2" 'BEGIN{printf "%+.1f 点", (a-b)*100}' ;; esac; }

log "===== S1.6 开始（checkpoint=${CKPT}）====="
run_one gsm8k
run_one math

G=$(acc_of "tool_gsm8k_${CKPT}_cot_first_tok2048")
M=$(acc_of "tool_math_${CKPT}_cot_first_tok2048")

{
  echo "S1.6 cot_first 判读表（$(date '+%Y-%m-%d %H:%M:%S')）"
  echo "checkpoint: ${CKPT}（单轮 2048，多轮上下文上限 8192）"
  echo
  echo "GSM8K  default ${BASE_GSM8K}  |  cot_first ${G}  (Δ $(delta "$G" "$BASE_GSM8K"))  |  天花板(纯CoT) ${CEIL_GSM8K}"
  echo "MATH   default ${BASE_MATH}  |  cot_first ${M}  (Δ $(delta "$M" "$BASE_MATH"))  |  天花板(纯CoT) ${CEIL_MATH}"
  echo
  echo "读法：MATH 若从 52.4 明显上升 → 「ReAct 提示词压掉推理形态」这条假设成立，"
  echo "     剩下的天花板差距再去做 S3 冷启动 SFT；若仍不动 → 格式假设彻底排除，只能改权重。"
} | tee -a "$LOG" | tee "${RES}/s16_verdict.txt"

log "===== S1.6 结束 ====="
touch "$DONE"
