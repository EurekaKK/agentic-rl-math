#!/usr/bin/env bash
# S3 后半段：从 SFT 权重跑工具 RL 140 步（同口径），并在结束后合并 + 备份到 Drive。
#
# 前车之鉴（2026-11-21）：上一轮没挂 Drive，会话被回收后 20 小时训练全丢。
# 这里开跑前先验证 Drive 可写，训练期间靠 train_colab.sh 的按步同步，结束后强制核对。
set -uo pipefail
ROOT=${ROOT:-/content/agentic_rl}
DRIVE=${DRIVE:-/content/drive/MyDrive/agentic_rl/s3}
LOG=${LOG:-/content/logs/s3_rl.log}
SFT=${SFT:-/content/checkpoints/sft_tool_hf}
STEPS=${STEPS:-140}
mkdir -p "$(dirname "$LOG")"; : >"$LOG"
log(){ echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

mkdir -p "$DRIVE" 2>/dev/null || true
touch "$DRIVE/.write_test" 2>/dev/null || { log "✘ Drive 不可写，拒绝开跑（先 colab drivemount）"; exit 1; }
rm -f "$DRIVE/.write_test"
log "✔ Drive 可写：$DRIVE"
[ -f "$SFT/config.json" ] || { log "✘ 找不到 SFT 权重 $SFT（先跑 run_s3.sh）"; exit 1; }
log "▶ SFT 权重就绪：$(du -sh "$SFT" | cut -f1)"

log "▶ 起 RL：${STEPS} 步，从 SFT 权重出发"
MODEL="$SFT" STEPS="$STEPS" TRAIN_BS=32 SAVE_FREQ=25 RUN=grpo_tool_s3 \
FSDP_STRATEGY=fsdp2 ACTOR_MODEL_DTYPE=bfloat16 REF_MODEL_DTYPE=bfloat16 \
OFFLOAD_POLICY=false GPU_MEM=0.5 \
  bash "$ROOT/scripts/colab/train_colab.sh" 2>&1 | tee -a "$LOG" | tail -40
rc=${PIPESTATUS[0]}
log "训练进程退出码：$rc"

# 合并最后的 FSDP checkpoint 成 HF 权重并备份
LAST=$(ls -d /content/checkpoints/grpo_tool_s3/global_step_* 2>/dev/null | sort -V | tail -1)
if [ -n "$LAST" ]; then
  log "▶ 合并 $LAST → HF"
  python -m verl.model_merger merge --backend fsdp --local_dir "$LAST" \
    --target_dir /content/checkpoints/hf_grpo_tool_s3 2>&1 | tee -a "$LOG" | tail -5
  if [ -f /content/checkpoints/hf_grpo_tool_s3/config.json ]; then
    mkdir -p "$DRIVE/weights"
    rsync -a --timeout=1800 /content/checkpoints/hf_grpo_tool_s3 "$DRIVE/weights/" 2>&1 | tail -2
    log "↑ RL 权重已备份到 $DRIVE/weights/hf_grpo_tool_s3"
  else
    log "✘ 合并没产出 config.json"
  fi
else
  log "✘ 找不到任何 checkpoint"
fi

# 日志与曲线一起备份
rsync -a --timeout=600 /content/logs/ "$DRIVE/logs/" 2>&1 | tail -2 || true
log "===== S3-b 结束（rc=$rc）====="
touch /content/logs/s3_rl.done
