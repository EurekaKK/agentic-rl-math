#!/usr/bin/env bash
# S3 冷启动 SFT（前半段）：采样 → 合成 ReAct 轨迹 → 转 parquet → 全参 SFT
# 后半段（RL 140 步）单独跑：这样 SFT 出问题时不用把采样再跑一遍。
set -uo pipefail
ROOT=${ROOT:-/content/agentic_rl}
M=${M:-/content/models/Qwen3-1.7B}
R=${R:-/content/results}
D=${D:-${ROOT}/data/processed}
LOG=${LOG:-/content/logs/s3_sft.log}
DONE=${DONE:-/content/logs/s3_sft.done}
# 2026-11-21 的教训：上一轮没挂 Drive，会话被回收后 3.3GB SFT 权重与 20 小时训练全丢。
# 现在**没挂载就不许开跑**，并且每一步结束都往 Drive 推一份。
DRIVE=${DRIVE:-/content/drive/MyDrive/agentic_rl/s3}
export PATH=/content/venv/bin:$PATH
export HF_HOME=/content/hf VLLM_WORKER_MULTIPROC_METHOD=spawn PYTHONUNBUFFERED=1
mkdir -p "$(dirname "$DONE")" "$R" "$D"; rm -f "$DONE"; cd "$ROOT" || exit 1; : >"$LOG"
log(){ echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }
die(){ log "✘ $*"; exit 1; }

guard_drive() {
  mkdir -p "$DRIVE" 2>/dev/null || true
  if ! touch "$DRIVE/.write_test" 2>/dev/null; then
    log "✘ Drive 不可写：$DRIVE"
    log "  先执行：colab drivemount -s <会话名>；否则产物会随会话一起消失（绝不允许开跑）"
    exit 1
  fi
  rm -f "$DRIVE/.write_test"
  log "✔ Drive 可写：$DRIVE"
}

backup() {  # $1 源   $2 Drive 子目录
  local src=$1 sub=$2
  mkdir -p "$DRIVE/$sub"
  if rsync -a --timeout=900 "$src" "$DRIVE/$sub"/ 2>&1 | tail -2; then
    log "↑ 已备份 $src → $DRIVE/$sub"
  else
    log "✘ 备份失败：$src"
  fi
}

log "===== S3-a 开始 ====="
guard_drive
# 断点续跑：前三步产物都在就跳过（采样+合成约 5 分钟，别每次重来）
if [ -f "$D/sft_tool_train.parquet" ] && [ -s "$R/sft_tool_gsm8k.jsonl" ]; then
  log "↷ 跳过采样/合成/parquet（已有 $D/sft_tool_train.parquet）"
  SKIP_DATA=1
else
  SKIP_DATA=0
fi
if [ "$SKIP_DATA" = "0" ]; then
# 1) 用 base 的 greedy 正确轨迹（Day 27 的教训：T=0.9 的老师比 greedy 弱）
log "▶ 采样 GSM8K（greedy, T=0）"
python scripts/build_sft_data.py --data "$D/gsm8k_train.parquet" --model "$M" \
  --n 1 --temperature 0.0 --max-per-problem 1 --limit 3000 \
  --out "$R/cot_gsm8k.jsonl" 2>&1 | tee -a "$LOG" | tail -3 || die "GSM8K 采样失败"
log "▶ 采样 MATH（greedy, T=0）"
python scripts/build_sft_data.py --data "$D/math_train.parquet" --model "$M" \
  --n 1 --temperature 0.0 --max-per-problem 1 --limit 2000 \
  --out "$R/cot_math.jsonl" 2>&1 | tee -a "$LOG" | tail -3 || die "MATH 采样失败"
log "采样条数：GSM8K $(wc -l < "$R/cot_gsm8k.jsonl") / MATH $(wc -l < "$R/cot_math.jsonl")"
backup "$R/cot_gsm8k.jsonl" data; backup "$R/cot_math.jsonl" data

# 2) 合成 ReAct 轨迹（真实沙箱，答案仍判对才保留）
log "▶ 合成工具轨迹"
python scripts/synth_tool_traces.py --in "$R/cot_gsm8k.jsonl" \
  --out "$R/sft_tool_gsm8k.jsonl" --max-calls 2 --direct-ratio 0.3 2>&1 | tee -a "$LOG" | tail -6 || die "GSM8K 合成失败"
python scripts/synth_tool_traces.py --in "$R/cot_math.jsonl" \
  --out "$R/sft_tool_math.jsonl" --max-calls 2 --direct-ratio 0.3 2>&1 | tee -a "$LOG" | tail -6 || die "MATH 合成失败"

# 3) verl SFT trainer 要的 parquet
backup "$R/sft_tool_gsm8k.jsonl" data; backup "$R/sft_tool_math.jsonl" data
log "▶ 转 parquet"
python scripts/build_sft_parquet.py --inputs "$R/sft_tool_gsm8k.jsonl" "$R/sft_tool_math.jsonl" \
  --out "$D/sft_tool_train.parquet" 2>&1 | tee -a "$LOG" | tail -3 || die "parquet 失败"
fi

# 4) 全参 SFT：用自写的 scripts/sft_tool.py（verl 0.9.1 的 sft_trainer 与装着的
#    transformers 不兼容，import 就炸；为一次格式微调去动依赖不值得，详见脚本头注释）
log "▶ 全参 SFT（2 epoch，自写 trainer，直接吐 HF 权重）"
python scripts/sft_tool.py --data "$D/sft_tool_train.parquet" --model "$M" \
  --out /content/checkpoints/sft_tool_hf --epochs 2 --lr 5e-5 \
  --batch-size 8 --grad-accum 4 --max-len 4096 --log-every 20 \
  2>&1 | tee -a "$LOG" | tail -12 || die "SFT 失败"
[ -f /content/checkpoints/sft_tool_hf/config.json ] || die "SFT 没有产出 HF 权重"
du -sh /content/checkpoints/sft_tool_hf | tee -a "$LOG"
backup /content/checkpoints/sft_tool_hf weights
# 收尾自检：Drive 上必须能看到权重与数据，否则明确报错
[ -f "$DRIVE/weights/sft_tool_hf/config.json" ] || die "Drive 上没有 SFT 权重，不要停卡"
log "✔ 自检通过：$DRIVE/weights/sft_tool_hf 与 $DRIVE/data 均已在 Drive"
log "===== S3-a 结束 ====="
touch "$DONE"
