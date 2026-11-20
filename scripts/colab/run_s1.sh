#!/usr/bin/env bash
# S1 干预评测（阶段 3.5 门禁第一步）：只花评测机时，不训练。
#
# 问的问题：**同一份 step140 权重**，把「工具」这个变量拿掉会怎样？
#
# ⚠️ 2026-11-20 踩过的坑，别再犯：不能用 `MAX_TURNS=1` 冒充「禁止调工具」。
#    实测那样模型仍会发起工具调用（74% 的题），但一轮之后 observation 永远回不来，
#    GSM8K 只剩 19.1%——量到的是「被截断的 ReAct」，不是「无工具 CoT」。
#    正确的自变量是**换 prompt**：同一权重用纯 CoT prompt 跑（zeroshot_ckpt）。
#
# 三条评测：
#   1. GSM8K 纯 CoT（无工具）@ step140  ← 对照 67.2%（带工具 4 轮）
#   2. MATH  纯 CoT（无工具）@ step140  ← 对照 52.4%
#   3. MATH  带工具 4 轮 + 单轮上限 2048 ← 对照 52.4%（查截断口径）
#
# 用法（Colab VM，setsid）：setsid bash scripts/colab/run_s1.sh >/dev/null 2>&1 &
# 结束标记：/content/logs/s1.done；判读表：/content/results/s1_verdict.txt
set -uo pipefail

ROOT=${ROOT:-/content/agentic_rl}
RES=${RES:-/content/results}
LOG=${LOG:-/content/logs/s1.log}
DONE=${DONE:-/content/logs/s1.done}
CKPT=${CKPT:-global_step_140}

# 主实验基线（Day 33 全量评测，带工具 4 轮）
BASE_GSM8K=${BASE_GSM8K:-0.672}
BASE_MATH=${BASE_MATH:-0.524}

mkdir -p "$(dirname "$DONE")" "$RES"
rm -f "$DONE"
cd "$ROOT" || { echo "找不到 $ROOT"; exit 1; }
: >"$LOG"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

run_one() {  # $1 描述  $2 mode  $3 dataset  $4 max_turns  $5 max_tokens
  local desc=$1 mode=$2 ds=$3 turns=${4:-4} tokens=${5:-}
  if [ "$mode" != "zeroshot_ckpt" ] && [ "$turns" = "1" ]; then
    log "✘ 拒绝执行：MAX_TURNS=1 不是「禁止调工具」，见本脚本头部说明"
    return 1
  fi
  log "▶ 开始：${desc}（mode=${mode} dataset=${ds} turns=${turns} tokens=${tokens:-默认}）"
  if MAX_TURNS="$turns" MAX_TOKENS="$tokens" bash scripts/colab/eval_colab.sh "$mode" "$ds" "$CKPT" 2>&1 | tee -a "$LOG"; then
    log "✔ 完成：${desc}"
  else
    log "✘ 失败：${desc}（继续下一步，末尾判读表标 MISSING）"
  fi
}

acc_of() {  # $1 = 结果前缀（不含 .log）
  local f="${RES}/$1.log"
  [ -f "$f" ] || { echo "MISSING"; return; }
  # 注意精度：printf "%.1f" 会把 0.613 变成 0.6，判读表的 Δ 就会失真
  grep -o 'acc=[0-9.]*%' "$f" | tail -1 | tr -d 'acc=%' | awk '{printf "%.4f", $1/100}' || echo MISSING
}

delta() {
  case "$1" in MISSING|"") echo "n/a" ;; *) awk -v a="$1" -v b="$2" 'BEGIN{printf "%+.1f 点", (a-b)*100}' ;; esac
}

judge() {  # $1 实测 $2 基线 $3 「高/低于基线说明什么」
  case "$1" in
    MISSING|"") echo "缺数据" ;;
    *) awk -v a="$1" -v b="$2" -v msg="$3" 'BEGIN{
         d=(a-b)*100;
         if (d>=1.0) printf "高于基线 %.1f 点 → %s", d, msg;
         else if (d<=-1.0) printf "低于基线 %.1f 点 → 工具在该题型上净正（去掉它掉分）", -d;
         else printf "与基线持平（%.1f 点）→ 工具在该题型上无净作用", d;
       }' ;;
  esac
}

log "===== S1 开始（checkpoint=${CKPT}）====="
log "组 A/B：换 prompt 拿掉工具；组 C：带工具但放宽单轮上限"
run_one "GSM8K 纯 CoT（无工具）" zeroshot_ckpt gsm8k 4 ""
run_one "MATH 纯 CoT（无工具）" zeroshot_ckpt math 4 ""
run_one "MATH 带工具 4 轮 / 单轮 2048" tool math 4 "2048"

G=$(acc_of "cot_notool_gsm8k_${CKPT}")
M=$(acc_of "cot_notool_math_${CKPT}")
M2=$(acc_of "tool_math_${CKPT}_tok2048")

{
  echo "S1 判读表（$(date '+%Y-%m-%d %H:%M:%S')）"
  echo "checkpoint: ${CKPT}（带工具的基线来自 Day 33 的 4 轮全量）"
  echo
  echo "GSM8K  带工具  ${BASE_GSM8K}  |  纯 CoT（无工具）  ${G}  |  Δ $(delta "$G" "$BASE_GSM8K")"
  echo "       $(judge "$G" "$BASE_GSM8K" "工具在 GSM8K 上是净负")"
  echo
  echo "MATH   带工具  ${BASE_MATH}  |  纯 CoT（无工具）  ${M}  |  Δ $(delta "$M" "$BASE_MATH")"
  echo "       $(judge "$M" "$BASE_MATH" "工具在 MATH 上也是净负")"
  echo
  echo "MATH   单轮1024  ${BASE_MATH}  |  单轮2048  ${M2}  |  Δ $(delta "$M2" "$BASE_MATH")"
  echo "       $(judge "$M2" "$BASE_MATH" "截断在吃分 → 主结果需按新口径重测")"
  echo
  echo "（Δ 正 = 该组高于带工具基线；判读阈值 ±1.0 点）"
} | tee -a "$LOG" | tee "${RES}/s1_verdict.txt"

log "===== S1 结束 ====="
touch "$DONE"
