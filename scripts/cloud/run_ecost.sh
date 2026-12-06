#!/usr/bin/env bash
# 租的机器上跑 E-cost：训练 → 合并 → 两格评测。一条命令到底。
#
#   RUN=grpo_tool_ecost STEPS=20 CALL_COST=0.3 INIT_MODEL=/root/data/models/e8_step100 \
#     bash scripts/cloud/run_ecost.sh
#
# 前置：scripts/cloud/setup.sh 已跑过；INIT_MODEL 是 E8 的 HF 权重目录
# （从本地 scp 上去：results/grpo_tool_e8c/hf/global_step_100/）。
set -uo pipefail

ROOT=${ROOT:-/root}
REPO=${REPO:-${ROOT}/agentic_rl}
VENV=${VENV:-${ROOT}/venv}
RUN=${RUN:-grpo_tool_ecost}
STEPS=${STEPS:-20}
CALL_COST=${CALL_COST:-0.3}
# 默认关闭按家族惩罚（W=0.0），保证 E-cost 是纯净的按次收费实验
W=${W:-0.0}
RATIO=${RATIO:-1.0}
TEMPERATURE=${TEMPERATURE:-1.0}
TOP_P=${TOP_P:-1.0}
ENTROPY_COEFF=${ENTROPY_COEFF:-0.0}
PROMPT_VARIANT=${PROMPT_VARIANT:-default}
EVAL_MATH=${EVAL_MATH:-1}
INIT_MODEL=${INIT_MODEL:-${ROOT}/data/models/e8_step100}
SEED=${SEED:-1}
DATA=${DATA:-${ROOT}/data/processed}
RES=${RES:-${ROOT}/results/${RUN}}
LOG=${ROOT}/logs/${RUN}_ecost.log
export PATH="${VENV}/bin:${PATH}"
export HF_HOME=${HF_HOME:-${ROOT}/hf} PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=true
mkdir -p "${RES}" "${ROOT}/logs"
exec > >(tee -a "${LOG}") 2>&1

say() { echo "== [$(date '+%H:%M:%S')] $*"; }
die() { echo "!! $*"; exit 1; }

[ -f "${INIT_MODEL}/model.safetensors" ] || die "起点权重不存在：${INIT_MODEL}（先 scp E8 的 global_step_100 上去）"
CUDA_VER=$(nvidia-smi | grep -oE "CUDA Version: [0-9]+\.[0-9]+" | head -1 | grep -oE "[0-9]+\.[0-9]+" || true)
say "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1) | CUDA ${CUDA_VER:-?} | 内存 $(free -g | awk '/^Mem:/{print $2}') GB"

# 显存自适应（照抄 notes/day31.md 在 L4 24G 上验证过的那组）：
#   fp32 model_dtype + FSDP1 会让 1.7B 的副本占 6.88GB，再叠加 pin_memory offload 直接顶爆；
#   换 fsdp2 + model_dtype=bf16 + offload_policy=true 后省 ~17GB 内存 / ~11GB 显存。
VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
if [ "${VRAM_MIB:-999999}" -lt 45000 ]; then
  export FSDP_STRATEGY=${FSDP_STRATEGY:-fsdp2}
  export ACTOR_MODEL_DTYPE=${ACTOR_MODEL_DTYPE:-bfloat16}
  export REF_MODEL_DTYPE=${REF_MODEL_DTYPE:-bfloat16}
  export OFFLOAD_POLICY=${OFFLOAD_POLICY:-true}
  export REF_OFFLOAD=${REF_OFFLOAD:-true}
  export ACTOR_OFFLOAD=${ACTOR_OFFLOAD:-false}
  export ROLLOUT_GPU_MEM=${ROLLOUT_GPU_MEM:-0.25}
  export GRAD_CKPT=${GRAD_CKPT:-true}
  say "显存 ${VRAM_MIB} MiB < 45GB → 启用 fsdp2 + bf16 + offload_policy + GPU_MEM=${ROLLOUT_GPU_MEM}"
else
  export FSDP_STRATEGY=${FSDP_STRATEGY:-fsdp2}
  export ACTOR_MODEL_DTYPE=${ACTOR_MODEL_DTYPE:-bfloat16}
  export REF_MODEL_DTYPE=${REF_MODEL_DTYPE:-bfloat16}
  export ROLLOUT_GPU_MEM=${ROLLOUT_GPU_MEM:-0.45}
  say "显存 ${VRAM_MIB} MiB ≥ 45GB → 不开 offload，GPU_MEM=${ROLLOUT_GPU_MEM}"
fi

# 混合训练集（musttool 30%，按 PROMPT_VARIANT 构造）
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
  say "构建 ${MIX_FILE}（variant=${PROMPT_VARIANT}）"
  cd "${REPO}"
  [ -f "${GSM_TOOL}" ] && [ -f "${MATH_TOOL}" ] || "${VENV}/bin/python" scripts/build_tool_data.py \
    --dataset all --out-dir "${DATA}" --prompt-variant "${PROMPT_VARIANT}" 2>&1 | tail -4
  "${VENV}/bin/python" scripts/build_mix_data.py \
    --gsm "${GSM_TOOL}" --math "${MATH_TOOL}" \
    --musttool "${ROOT}/data/datasets/musttool.jsonl" --musttool-repeat 32 \
    --out "${MIX_FILE}" 2>&1 | tail -4
fi

say "训练 ${RUN}：STEPS=${STEPS} CALL_COST=${CALL_COST} W=${W} RATIO=${RATIO} T=${TEMPERATURE} P=${TOP_P} ENT=${ENTROPY_COEFF} VARIANT=${PROMPT_VARIANT} SEED=${SEED}"
cd "${REPO}"
rm -f /tmp/reward_debug.txt
env MODEL="${INIT_MODEL}" DATA_DIR="${DATA}" STEPS="${STEPS}" SEED="${SEED}" TRAIN_BS=32 MINI_BS=16 SAVE_FREQ=5 \
    SELECTIVE_REWARD_WEIGHT="${W}" SELECTIVE_PENALTY_RATIO="${RATIO}" CALL_COST="${CALL_COST}" \
    TEMPERATURE="${TEMPERATURE}" TOP_P="${TOP_P}" ENTROPY_COEFF="${ENTROPY_COEFF}" \
    TOOL_REWARD_WEIGHT=0.0 REWARD_DEBUG=1 \
    TRAIN_FILES="${MIX_FILE}" RUN="${RUN}" CKPT_SYNC=0 AUTO_FINISH=0 \
    OUT_DIR="${ROOT}/checkpoints/${RUN}" LOG_DIR="${ROOT}/logs" RES_DIR="${RES}" \
    bash configs/grpo_tool_qwen3_1_7b.sh || die "训练失败，看 ${LOG}"
[ -f /tmp/reward_debug.txt ] && head -n 2 /tmp/reward_debug.txt

# 合并成 HF
CKPT="${ROOT}/checkpoints/${RUN}/global_step_${STEPS}"
HF="${RES}/hf_${RUN}/global_step_${STEPS}"
say "合并 ${CKPT}/actor → ${HF}"
PYTHONPATH="${REPO}/src" "${VENV}/bin/python" -m verl.model_merger merge \
  --backend fsdp --local_dir "${CKPT}/actor" --target_dir "${HF}" 2>&1 | tail -3
[ -f "${HF}/model.safetensors" ] || die "合并失败"
du -sh "${HF}"

# 评测（prompt_variant 与训练对齐）
eval_cell() { # $1=名字 $2=data $3=dataset
  say "评测 $1（variant=${PROMPT_VARIANT}）"
  cd "${REPO}"
  PATH="${VENV}/bin:${PATH}" "${VENV}/bin/python" scripts/eval_react.py \
    --data "$2" --dataset "$3" --model "${HF}" \
    --max-turns 4 --max-tokens 2048 --max-model-len 8192 \
    --prompt-variant "${PROMPT_VARIANT}" --gpu-memory-utilization 0.85 \
    --out "${RES}/$1.jsonl" 2>&1 | tail -3
}
eval_cell "musttool_${PROMPT_VARIANT}" "${ROOT}/data/datasets/musttool.jsonl" gsm8k
eval_cell "gsm8k_full_${PROMPT_VARIANT}" "${DATA}/gsm8k_test.parquet" gsm8k
if [ "${EVAL_MATH}" = "1" ] && [ -f "${DATA}/math500_test.parquet" ]; then
  eval_cell "math500_${PROMPT_VARIANT}" "${DATA}/math500_test.parquet" math
elif [ "${EVAL_MATH}" = "1" ] && [ -f "${ROOT}/data/datasets/math500_test.jsonl" ]; then
  eval_cell "math500_${PROMPT_VARIANT}" "${ROOT}/data/datasets/math500_test.jsonl" math
fi

say "完成。产物：${HF}、${RES}/*.jsonl"
say "别忘了：bash scripts/cloud/pull.sh 把权重和明细拉回本地，然后关机"
