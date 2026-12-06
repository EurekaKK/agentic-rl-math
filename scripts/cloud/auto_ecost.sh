#!/usr/bin/env bash
# 远端无人值守链：等环境就绪 → 建数据 → 训练 20 步 → 合并 → 两格评测 → 写 DONE。
# 由 tmux 承载，SSH 断了也不影响。
set -uo pipefail
ROOT=${ROOT:-/root/autodl-tmp}
REPO=${REPO:-${ROOT}/agentic_rl}
V=${V:-${ROOT}/venv}
export PATH="${V}/bin:/usr/local/cuda/bin:${PATH}"
export PYTHON="${V}/bin/python"
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HOME=${HF_HOME:-${ROOT}/hf}
export PYTHONUNBUFFERED=1
RUN=${RUN:-grpo_tool_ecost}
STEPS=${STEPS:-20}
CALL_COST=${CALL_COST:-0.3}
# 关键：E-cost 的核心是「纯按次收费，与 task_family 解耦」，默认关闭家族惩罚（0.0）。
# 之前写死 1.0 会把家族罚 1.0 和调用扣 0.3 混在一起，导致实验结论混淆。
W=${W:-0.0}
RATIO=${RATIO:-1.0}
TEMPERATURE=${TEMPERATURE:-1.0}
TOP_P=${TOP_P:-1.0}
ENTROPY_COEFF=${ENTROPY_COEFF:-0.0}
PROMPT_VARIANT=${PROMPT_VARIANT:-default}
SEED=${SEED:-1}
EVAL_MATH=${EVAL_MATH:-1}
INIT=${INIT:-${ROOT}/data/models/e8_step100}
DATA=${DATA:-${ROOT}/data/processed}
RES=${RES:-${ROOT}/results/${RUN}}
LOG=${ROOT}/logs/auto_${RUN}.log
mkdir -p "${RES}" "${ROOT}/logs"
say() { echo "== [$(date '+%H:%M:%S')] $*" | tee -a "${LOG}"; }

# 1) 等环境就绪（最多 90 分钟）
say "等待环境就绪"
for i in $(seq 1 90); do
  if "${V}/bin/python" -c "import torch, vllm, verl.trainer.main_ppo" 2>/dev/null; then say "环境 OK"; break; fi
  [ "${i}" = "90" ] && { say "!! 环境 90 分钟没就绪，退出"; exit 1; }
  sleep 60
done

# 2) 数据（按 PROMPT_VARIANT 构造工具版 + mix，默认 default 复用已有文件）
if [ "${PROMPT_VARIANT}" = "default" ]; then
  MIX_FILE="${DATA}/mix_train_tool.parquet"
  GSM_TOOL="${DATA}/gsm8k_train_tool.parquet"
  MATH_TOOL="${DATA}/math_train_tool.parquet"
else
  MIX_FILE="${DATA}/mix_train_tool_${PROMPT_VARIANT}.parquet"
  GSM_TOOL="${DATA}/gsm8k_train_tool_${PROMPT_VARIANT}.parquet"
  MATH_TOOL="${DATA}/math_train_tool_${PROMPT_VARIANT}.parquet"
fi

if [ ! -f "${MIX_FILE}" ]; then
  say "构建工具数据 + mix（variant=${PROMPT_VARIANT}）"
  cd "${REPO}"
  [ -f "${GSM_TOOL}" ] && [ -f "${MATH_TOOL}" ] || "${V}/bin/python" scripts/build_tool_data.py \
    --dataset all --out-dir "${DATA}" --prompt-variant "${PROMPT_VARIANT}" 2>&1 | tail -4
  "${V}/bin/python" scripts/build_mix_data.py --gsm "${GSM_TOOL}" \
    --math "${MATH_TOOL}" --musttool "${ROOT}/data/datasets/musttool.jsonl" \
    --musttool-repeat 32 --out "${MIX_FILE}" 2>&1 | tail -4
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

say "训练开始 ${RUN}（STEPS=${STEPS} CALL_COST=${CALL_COST} W=${W} T=${TEMPERATURE} P=${TOP_P} ENT=${ENTROPY_COEFF} VARIANT=${PROMPT_VARIANT}）"
cd "${REPO}"
rm -f /tmp/reward_debug.txt
env MODEL="${INIT}" DATA_DIR="${DATA}" STEPS="${STEPS}" SEED="${SEED}" TRAIN_BS=32 MINI_BS=16 SAVE_FREQ="${STEPS}" \
    SELECTIVE_REWARD_WEIGHT="${W}" SELECTIVE_PENALTY_RATIO="${RATIO}" CALL_COST="${CALL_COST}" \
    TEMPERATURE="${TEMPERATURE}" TOP_P="${TOP_P}" ENTROPY_COEFF="${ENTROPY_COEFF}" \
    TOOL_REWARD_WEIGHT=0.0 REWARD_DEBUG=1 \
    TRAIN_FILES="${MIX_FILE}" RUN="${RUN}" CKPT_SYNC=0 AUTO_FINISH=0 \
    OUT_DIR="${ROOT}/checkpoints/${RUN}" LOG_DIR="${ROOT}/logs" RES_DIR="${RES}" \
    bash configs/grpo_tool_qwen3_1_7b.sh >> "${LOG}" 2>&1 || { say "!! 训练失败"; exit 1; }
[ -f /tmp/reward_debug.txt ] && head -n 2 /tmp/reward_debug.txt | tee -a "${LOG}"

say "合并 HF"
CKPT="${ROOT}/checkpoints/${RUN}/global_step_${STEPS}"
HF="${RES}/hf_${RUN}/global_step_${STEPS}"
PYTHONPATH="${REPO}/src" "${V}/bin/python" -m verl.model_merger merge \
  --backend fsdp --local_dir "${CKPT}/actor" --target_dir "${HF}" >> "${LOG}" 2>&1
[ -f "${HF}/model.safetensors" ] || { say "!! 合并失败"; exit 1; }
say "合并完成 $(du -sh "${HF}" | cut -f1)"

# 4) 评测（结果直接写进 ${RES}，本地会 rsync 走；prompt_variant 与训练对齐）
eval_cell() {
  say "评测 $1（variant=${PROMPT_VARIANT}）"
  cd "${REPO}"
  PATH="${V}/bin:${PATH}" "${V}/bin/python" scripts/eval_react.py \
    --data "$2" --dataset "$3" --model "${HF}" --max-turns 4 --max-tokens 2048 \
    --max-model-len 8192 --prompt-variant "${PROMPT_VARIANT}" --gpu-memory-utilization 0.85 \
    --out "${RES}/$1.jsonl" >> "${LOG}" 2>&1
}
eval_cell "musttool_${PROMPT_VARIANT}" "${ROOT}/data/datasets/musttool.jsonl" gsm8k
eval_cell "gsm8k_full_${PROMPT_VARIANT}" "${DATA}/gsm8k_test.parquet" gsm8k
if [ "${EVAL_MATH}" = "1" ] && [ -f "${DATA}/math500_test.parquet" ]; then
  eval_cell "math500_${PROMPT_VARIANT}" "${DATA}/math500_test.parquet" math
elif [ "${EVAL_MATH}" = "1" ] && [ -f "${ROOT}/data/datasets/math500_test.jsonl" ]; then
  eval_cell "math500_${PROMPT_VARIANT}" "${ROOT}/data/datasets/math500_test.jsonl" math
fi

say "全部完成"
echo "DONE $(date '+%F %T')" > "${ROOT}/logs/AUTO_DONE_${RUN}"
