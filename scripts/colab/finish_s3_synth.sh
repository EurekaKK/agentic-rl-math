#!/usr/bin/env bash
# S3 合成收尾：全量校验 + 写报告 + 弹 macOS 通知。幂等，跑几次都行。
#
#   bash scripts/colab/finish_s3_synth.sh
#
# 由 Orca automation（每 10 分钟唤醒 pi agent）在合成结束后调用。
set -uo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "${REPO}"
OUT=results/s3_synth
mkdir -p "${OUT}"

say() { printf '== [%s] %s\n' "$(date '+%m-%d %H:%M:%S')" "$*" | tee -a "${OUT}/finish.log"; }

# 注意：`pgrep -f synth_teacher_traces` 会**匹配到调用者自己的命令行**（字符串出现在
# 参数里），于是永远显示"还在跑"，收尾永远不触发（2026-11-30 被这个坑拖了半小时）。
# 用方括号打断自我匹配：正则 `[s]ynth...` 不匹配字面量 "[s]ynth..." 自身。
RUNNING=$(pgrep -f "[s]ynth_teacher_traces" | wc -l | tr -d ' ')
GSM=$(wc -l < data/processed/sft/teacher_gsm8k.jsonl 2>/dev/null || echo 0)
MATH=$(wc -l < data/processed/sft/teacher_math.jsonl 2>/dev/null || echo 0)
say "合成进程 ${RUNNING} 个；gsm8k ${GSM} 条，math ${MATH} 条"

if [ "${RUNNING}" != "0" ]; then
  say "还在跑，退出（下次再叫）"
  exit 0
fi

say "合成已结束，开始全量校验"
.venv/bin/python scripts/validate_sft_data.py \
  "data/processed/sft/teacher_gsm8k.jsonl" "data/processed/sft/teacher_math.jsonl" \
  --report "${OUT}/REPORT.md" 2>&1 | tail -30

TOTAL=$((GSM + MATH))
say "校验完成，合计 ${TOTAL} 条"

# macOS 通知：能弹就弹，弹不了不影响结论
osascript -e "display notification \"S3 合成完成：${TOTAL} 条（gsm8k ${GSM} / math ${MATH}），校验报告已写\" with title \"pi · S3\" sound name \"Glass\"" 2>/dev/null \
  && say "已弹通知" || say "通知弹不出来（可能没授屏）"

echo "- $(date '+%m-%d %H:%M') | 完成 | gsm8k ${GSM} | math ${MATH}" >> "${OUT}/PROGRESS.md"
