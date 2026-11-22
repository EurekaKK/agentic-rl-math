#!/usr/bin/env bash
# 在 Colab 上合并 S3 的 FSDP checkpoint 成 HF 权重，然后跑 GSM8K / MATH 全量评测。
#
# 两个坑（2026-11-22 实测）：
# 1. FSDP ckpt 根目录没有 config.json，合并器会去 HF hub 找 → `validate_repo_id` 报错。
#    而 `actor/huggingface/` 里只有 tokenizer_config.json，缺 config.json。
#    解决：把 base 模型的 config/tokenizer 文件拷进 `actor/huggingface/` 再合并。
# 2. Drive FUSE 上直接合并很慢，先把 9.7 GB 拷到本地 SSD。
set -uo pipefail

export PATH=/content/venv/bin:$PATH
DRIVE=${DRIVE:-/content/drive/MyDrive/agentic_rl}
CKPT=${CKPT:-$DRIVE/checkpoints/grpo_tool_s3/global_step_140}
LOG=${LOG:-/content/logs/merge2.log}
BASE=${BASE:-/content/models/Qwen3-1.7B}
OUT=${OUT:-/content/checkpoints/hf_grpo_tool_s3}
TAG=${TAG:-global_step_s3rl}

mkdir -p "$(dirname "$LOG")"; : >"$LOG"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

if [ ! -d /content/ck_local/actor ]; then
  log "复制 checkpoint 到本地 SSD"
  mkdir -p /content/ck_local
  rsync -a --timeout=1800 "$CKPT"/ /content/ck_local/ 2>&1 | tail -2
fi
log "本地 ckpt: $(du -sh /content/ck_local | cut -f1)"

# 补 config / tokenizer（见脚本头注释）：合并器读的是 <ckpt>/huggingface，
# 而 verl 写盘时只在这个目录里放了 tokenizer_config.json。
mkdir -p /content/ck_local/huggingface
for f in config.json generation_config.json tokenizer.json tokenizer_config.json merges.txt vocab.json chat_template.jinja; do
  [ -f "$BASE/$f" ] && cp -f "$BASE/$f" /content/ck_local/huggingface/ 2>/dev/null
  [ -f "$BASE/$f" ] && cp -f "$BASE/$f" /content/ck_local/actor/huggingface/ 2>/dev/null
done
log "huggingface 内的配置: $(ls /content/ck_local/huggingface | tr '\n' ' ')"

rm -rf "$OUT"
log "▶ 合并 FSDP → HF"
# --local_dir 必须指到 actor/：fsdp_config.json、model_world_size_1_rank_0.pt、
# huggingface/（含 config.json）三样都只在这个子目录里同时齐备（2026-11-22 实测三次才定位）。
python -m verl.model_merger merge --backend fsdp --local_dir /content/ck_local/actor --target_dir "$OUT" 2>&1 | tee -a "$LOG" | tail -6
if [ ! -f "$OUT/config.json" ]; then
  log "✘ 合并失败"; touch /content/logs/merge2.done; exit 1
fi
log "✔ 合并完成 $(du -sh "$OUT" | cut -f1)"

mkdir -p /content/results/hf_grpo_tool
ln -sfn "$OUT" "/content/results/hf_grpo_tool/$TAG"

log "▶ GSM8K 全量（4 轮）"
bash /content/agentic_rl/scripts/colab/eval_colab.sh tool gsm8k "$TAG" 2>&1 | tail -2 | tee -a "$LOG"
log "▶ MATH 全量（单轮 2048）"
MAX_TOKENS=2048 bash /content/agentic_rl/scripts/colab/eval_colab.sh tool math "$TAG" 2>&1 | tail -2 | tee -a "$LOG"

log "★ 结果"
grep -h 'react agent' "/content/results/tool_gsm8k_${TAG}.log" "/content/results/tool_math_${TAG}_tok2048.log" 2>/dev/null | tee -a "$LOG"

# 合并权重回传 Drive（防止会话回收丢失）
mkdir -p "$DRIVE/s3/weights"
rsync -a --timeout=1800 "$OUT" "$DRIVE/s3/weights/" 2>&1 | tail -2
log "↑ 合并权重已备份到 $DRIVE/s3/weights/$(basename "$OUT")"

touch /content/logs/merge2.done
log "===== 结束 ====="
