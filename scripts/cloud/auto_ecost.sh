#!/usr/bin/env bash
# 远端无人值守链：等环境就绪 → 建数据 → 训练 20 步 → 合并 → 两格评测 → 写 DONE。
# 由 tmux 承载，SSH 断了也不影响。
set -uo pipefail
ROOT=${ROOT:-/root/autodl-tmp}
REPO=${REPO:-${ROOT}/agentic_rl}
V=${V:-${ROOT}/venv}
RUN=${RUN:-grpo_tool_ecost}
STEPS=${STEPS:-20}
CALL_COST=${CALL_COST:-0.3}
INIT=${INIT:-${ROOT}/data/models/e8_step100}
DATA=${DATA:-${ROOT}/data/processed}
RES=${RES:-${ROOT}/results}
LOG=${ROOT}/logs/auto_ecost.log
mkdir -p "${RES}" "${ROOT}/logs"
say() { echo "== [$(date '+%H:%M:%S')] $*" | tee -a "${LOG}"; }

# 1) 等环境就绪（最多 90 分钟）
say "等待环境就绪"
for i in $(seq 1 90); do
  if "${V}/bin/python" -c "import torch, vllm, verl.trainer.main_ppo" 2>/dev/null; then say "环境 OK"; break; fi
  [ "${i}" = "90" ] && { say "!! 环境 90 分钟没就绪，退出"; exit 1; }
  sleep 60
done

# 2) 数据（工具版 + mix）
if [ ! -f "${DATA}/mix_train_tool.parquet" ]; then
  say "构建工具数据 + mix"
  cd "${REPO}"
  [ -f "${DATA}/gsm8k_train_tool.parquet" ] || "${V}/bin/python" scripts/build_tool_data.py --dataset all --out-dir "${DATA}" 2>&1 | tail -2
  "${V}/bin/python" scripts/build_mix_data.py --gsm "${DATA}/gsm8k_train_tool.parquet" \
    --math "${DATA}/math_train_tool.parquet" --musttool "${ROOT}/data/datasets/musttool.jsonl" \
    --musttool-repeat 32 --out "${DATA}/mix_train_tool.parquet" 2>&1 | tail -2
fi

# 3) 训练（48G → 不开 offload；用 fsdp2 + bf16）
VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
if [ "${VRAM:-0}" -lt 45000 ]; then
  export FSDP_STRATEGY=fsdp2 ACTOR_MODEL_DTYPE=bfloat16 REF_MODEL_DTYPE=bfloat16 \
         OFFLOAD_POLICY=true REF_OFFLOAD=true ROLLOUT_GPU_MEM=0.25 GRAD_CKPT=true
  say "显存 ${VRAM} MiB → 开 offload"
else
  export FSDP_STRATEGY=fsdp2 ACTOR_MODEL_DTYPE=bfloat16 REF_MODEL_DTYPE=bfloat16 \
         OFFLOAD_POLICY=false REF_OFFLOAD=false ROLLOUT_GPU_MEM=0.45 GRAD_CKPT=true
  say "显存 ${VRAM} MiB → 不开 offload"
fi

say "训练开始 ${RUN}（${STEPS} 步，CALL_COST=${CALL_COST}）"
cd "${REPO}"
env MODEL="${INIT}" STEPS="${STEPS}" TRAIN_BS=32 MINI_BS=16 SAVE_FREQ=20 \
    SELECTIVE_REWARD_WEIGHT=1.0 SELECTIVE_PENALTY_RATIO=1.0 CALL_COST="${CALL_COST}" \
    TOOL_REWARD_WEIGHT=0.0 REWARD_DEBUG=1 \
    TRAIN_FILES="${DATA}/mix_train_tool.parquet" RUN="${RUN}" CKPT_SYNC=0 AUTO_FINISH=0 \
    OUT_DIR="${ROOT}/checkpoints/${RUN}" LOG_DIR="${ROOT}/logs" RES_DIR="${RES}" \
    bash configs/grpo_tool_qwen3_1_7b.sh >> "${LOG}" 2>&1 || { say "!! 训练失败"; exit 1; }
grep -oE 'penalty_ratio=[0-9.]+|call_cost=[0-9.]+' "${LOG}" | tail -2

say "合并 HF"
CKPT="${ROOT}/checkpoints/${RUN}/global_step_${STEPS}"
HF="${RES}/hf_${RUN}/global_step_${STEPS}"
PYTHONPATH="${REPO}/src" "${V}/bin/python" -m verl.model_merger merge \
  --backend fsdp --local_dir "${CKPT}/actor" --target_dir "${HF}" >> "${LOG}" 2>&1
[ -f "${HF}/model.safetensors" ] || { say "!! 合并失败"; exit 1; }
say "合并完成 $(du -sh "${HF}" | cut -f1)"

# 4) 两格评测（结果直接写进 ${RES}，本地会 rsync 走）
eval_cell() {
  say "评测 $1"
  cd "${REPO}"
  PATH="${V}/bin:${PATH}" "${V}/bin/python" scripts/eval_react.py \
    --data "$2" --dataset "$3" --model "${HF}" --max-turns 4 --max-tokens 2048 \
    --max-model-len 8192 --prompt-variant default --gpu-memory-utilization 0.85 \
    --out "${RES}/$1.jsonl" >> "${LOG}" 2>&1
}
eval_cell musttool_default "${ROOT}/data/datasets/musttool.jsonl" gsm8k
eval_cell gsm8k_full "${DATA}/gsm8k_test.parquet" gsm8k

say "全部完成"
echo "DONE $(date '+%F %T')" > "${ROOT}/logs/AUTO_DONE"
