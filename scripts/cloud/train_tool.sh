#!/usr/bin/env bash
# Day 31：启动带工具 GRPO 的正式训练（2×4090, FSDP=2 + vLLM TP=2）。
#
#   STEPS=300 bash scripts/cloud/train_tool.sh
#
# 训练放在 tmux 会话 grpo_tool 里，看门狗在 grpo_tool_watchdog，断线不停；
# 崩了自动 resume（最多 3 次），NaN 则停下等人。
set -euo pipefail

ROOT=${ROOT:-/root}
VENV=${VENV:-${ROOT}/venv}
REPO=${REPO:-${ROOT}/agentic_rl}
SESSION=${SESSION:-grpo_tool}
STEPS=${STEPS:-300}
GPU_COUNT=$(nvidia-smi -L | wc -l | tr -d ' ')
if [ "${GPU_COUNT}" -gt 2 ]; then GPU_COUNT=2; fi
NGPU=${NGPU:-${GPU_COUNT}}
TP=${TP:-${NGPU}}
ROLLOUT_GPU_MEM=${ROLLOUT_GPU_MEM:-0.4}
OUT_DIR=${OUT_DIR:-${ROOT}/checkpoints/grpo_tool}
# Day 34 消融：工具奖励权重（0.0 = 主实验口径；0.1/0.2 = 塑形组）
TOOL_REWARD_WEIGHT=${TOOL_REWARD_WEIGHT:-0.0}
RUN_LOG=${ROOT}/logs/${SESSION}_train.log
LAUNCH=${ROOT}/logs/run_${SESSION}.sh
mkdir -p "${ROOT}/logs"

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "!! tmux 会话 ${SESSION} 已经在跑；先 tmux kill-session -t ${SESSION}"
  exit 1
fi

cat > "${LAUNCH}" <<EOF
#!/usr/bin/env bash
cd ${REPO}
export STEPS=${STEPS} NGPU=${NGPU} TP=${TP} ROLLOUT_GPU_MEM=${ROLLOUT_GPU_MEM}
export OUT_DIR=${OUT_DIR} TOOL_REWARD_WEIGHT=${TOOL_REWARD_WEIGHT} PYTHON=${VENV}/bin/python
exec bash configs/grpo_tool_qwen3_1_7b.sh
EOF
chmod +x "${LAUNCH}"

: > "${RUN_LOG}"
tmux new-session -d -s "${SESSION}" "bash ${LAUNCH} >> ${RUN_LOG} 2>&1; echo EXIT=\$? >> ${RUN_LOG}"
tmux new-session -d -s "${SESSION}_watchdog" \
  "bash ${REPO}/scripts/cloud/watchdog.sh ${RUN_LOG} ${SESSION} bash ${LAUNCH}"

echo "训练已启动：tmux ${SESSION}（${STEPS} 步，NGPU=${NGPU} TP=${TP}）"
echo "日志：tail -f ${RUN_LOG}"
echo "看门狗：tmux ${SESSION}_watchdog"
