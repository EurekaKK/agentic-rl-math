#!/usr/bin/env bash
# 云端会话的第三步：GRPO 冒烟 → 按实测 step time 定步数 → 正式训练 + 看门狗。
#
#   bash scripts/cloud/train.sh                 # 默认按剩余小时数自动算步数
#   HOURS=12.5 bash scripts/cloud/train.sh      # 手动指定留给训练的小时数
#
# 两个设计前提（Day 23 定）：
#   1. 实例按时长预付，关机不退钱 → 崩了要「重启续跑」，不关机；
#   2. 磁盘会保留并计费 → checkpoint 留盘，下次开机 resume_mode=auto 接着跑。
set -euo pipefail

ROOT=${ROOT:-/root}
VENV=${VENV:-${ROOT}/venv}
REPO=${REPO:-${ROOT}/agentic_rl}
MODEL=${MODEL:-${ROOT}/data/models/Qwen3-1.7B}
DATA_DIR=${DATA_DIR:-${ROOT}/data/processed}
OUT_DIR=${OUT_DIR:-${ROOT}/checkpoints/grpo_reasoning}
LOGDIR=${ROOT}/logs
HOURS=${HOURS:-12.5}          # 留给训练的小时数（16h 块里扣掉 baseline 和收尾）
BUFFER_MIN=${BUFFER_MIN:-45}  # 收尾余量：评测、拉结果、确认 checkpoint
SMOKE_STEPS=${SMOKE_STEPS:-20}
MIN_STEPS=40
MAX_STEPS=${MAX_STEPS:-1000}
mkdir -p "${LOGDIR}" "${OUT_DIR}"
cd "${REPO}"

export MODEL DATA_DIR OUT_DIR NGPU=${NGPU:-1} PYTHON=${VENV}/bin/python
TRAIN="bash configs/grpo_reasoning_qwen3_1_7b.sh"

echo "==================== GRPO $(date '+%T') ===================="

# ---------- 1. 冒烟：确认不 OOM、reward 非零、测出 step time ----------
echo "== 冒烟 ${SMOKE_STEPS} 步 =="
SMOKE_LOG="${LOGDIR}/grpo_smoke.log"
START=$(date +%s)
if ! STEPS=${SMOKE_STEPS} ${TRAIN} > "${SMOKE_LOG}" 2>&1; then
  if grep -qiE "out of memory|MemoryError|Killed" "${SMOKE_LOG}"; then
    echo "!! 冒烟 OOM，降档重试（batch 32→16，rollout 显存 0.35→0.3）"
    TRAIN_BS=16 MINI_BS=8 MICRO_BS=1 ROLLOUT_GPU_MEM=0.3 \
      STEPS=${SMOKE_STEPS} ${TRAIN} > "${SMOKE_LOG}" 2>&1 || {
      echo "!! 降档后仍失败，看 ${SMOKE_LOG}"; tail -30 "${SMOKE_LOG}"; exit 1; }
    export TRAIN_BS=16 MINI_BS=8 MICRO_BS=1 ROLLOUT_GPU_MEM=0.3
  else
    echo "!! 冒烟失败，看 ${SMOKE_LOG} 的最后 30 行"; tail -30 "${SMOKE_LOG}"; exit 1
  fi
fi
ELAPSED=$(( $(date +%s) - START ))

# step time 用日志里每步的 timing_s/step 取中位数，避开第一分钟的模型加载和存盘抖动
STEP_SEC=$(grep -oE "timing_s/step:[0-9.]+" "${SMOKE_LOG}" | cut -d: -f2 | sort -n | \
  awk '{a[NR]=$1} END{if(NR==0)print 0; else printf "%.1f", a[int((NR+1)/2)]}')
STEP_MIN=$(awk -v s="${STEP_SEC}" 'BEGIN{printf "%.2f", s/60}')
echo "冒烟完成：墙钟 ${ELAPSED}s，稳态 ${STEP_SEC}s/步 = ${STEP_MIN} 分钟/步"

grep -qiE "pg_loss: *(nan|inf)" "${SMOKE_LOG}" && { echo "!! NaN loss"; exit 1; }

# ---------- 2. 按剩余时间算步数 ----------
STEPS=$(awk -v h="${HOURS}" -v b="${BUFFER_MIN}" -v m="${STEP_MIN}" -v lo="${MIN_STEPS}" -v hi="${MAX_STEPS}" \
  'BEGIN{s=int((h*60-b)/m); if(s<lo)s=lo; if(s>hi)s=hi; print s}')
echo "计划训练 ${STEPS} 步 ≈ $(awk -v s="${STEPS}" -v m="${STEP_MIN}" 'BEGIN{printf "%.1f", s*m/60}') 小时"

# ---------- 3. 正式训练（tmux 里跑，断线不停）+ 看门狗 ----------
RUN_LOG="${LOGDIR}/grpo_train.log"
: > "${RUN_LOG}"
tmux kill-session -t grpo 2>/dev/null || true
tmux new-session -d -s grpo \
  "MODEL=${MODEL} DATA_DIR=${DATA_DIR} OUT_DIR=${OUT_DIR} STEPS=${STEPS} NGPU=${NGPU} \
   ${TRAIN} >> ${RUN_LOG} 2>&1; echo EXIT=\$? >> ${RUN_LOG}"

cat > "${LOGDIR}/watchdog.sh" <<'WATCHDOG'
#!/usr/bin/env bash
# 看门狗：进程挂了就续跑（verl 的 resume_mode=auto 会接着最近的 checkpoint）；
# 出现 NaN 就停下等人，不再自动重启。不关机——块是预付的，关机不退钱。
set -u
RUN_LOG="$1"; TRAIN="$2"; MAX_RESTARTS=${3:-3}
restarts=0
while true; do
  sleep 60
  if grep -qiE "pg_loss: *(nan|inf)" "$RUN_LOG"; then
    echo "[watchdog $(date '+%T')] 检测到 NaN，停止自动重启" >> "$RUN_LOG"
    break
  fi
  if ! tmux has-session -t grpo 2>/dev/null; then
    if grep -q "^EXIT=0" "$RUN_LOG"; then
      echo "[watchdog $(date '+%T')] 训练正常结束" >> "$RUN_LOG"; break
    fi
    if [ "$restarts" -ge "$MAX_RESTARTS" ]; then
      echo "[watchdog $(date '+%T')] 已重启 ${restarts} 次，放弃" >> "$RUN_LOG"; break
    fi
    restarts=$((restarts+1))
    echo "[watchdog $(date '+%T')] 进程退出，第 ${restarts} 次重启（resume）" >> "$RUN_LOG"
    tmux new-session -d -s grpo "bash $TRAIN >> $RUN_LOG 2>&1; echo EXIT=\$? >> $RUN_LOG"
  fi
done
WATCHDOG
chmod +x "${LOGDIR}/watchdog.sh"
tmux new-session -d -s watchdog "bash ${LOGDIR}/watchdog.sh ${RUN_LOG} ${REPO}/configs/grpo_reasoning_qwen3_1_7b.sh"

echo "训练已在 tmux 会话 grpo 里启动，日志 ${RUN_LOG}"
echo "看门狗在 tmux 会话 watchdog 里，崩溃最多自动续跑 3 次"
echo "查看：tmux attach -t grpo   /   tail -f ${RUN_LOG}"
