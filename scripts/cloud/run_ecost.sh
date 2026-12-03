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
W=${W:-1.0}
RATIO=${RATIO:-1.0}
INIT_MODEL=${INIT_MODEL:-${ROOT}/data/models/e8_step100}
SEED=${SEED:-1}
DATA=${DATA:-${ROOT}/data/processed}
RES=${RES:-${ROOT}/results}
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

# 混合训练集（musttool 30%，与 E7/E8/C 同一份构造）
if [ ! -f "${DATA}/mix_train_tool.parquet" ]; then
  say "构建 mix_train_tool.parquet"
  cd "${REPO}"
  "${VENV}/bin/python" scripts/build_mix_data.py \
    --gsm "${DATA}/gsm8k_train_tool.parquet" --math "${DATA}/math_train_tool.parquet" \
    --musttool "${ROOT}/data/datasets/musttool.jsonl" --musttool-repeat 32 \
    --out "${DATA}/mix_train_tool.parquet" 2>&1 | tail -2
fi

say "训练 ${RUN}：STEPS=${STEPS} CALL_COST=${CALL_COST} W=${W} RATIO=${RATIO} SEED=${SEED}"
cd "${REPO}"
env MODEL="${INIT_MODEL}" STEPS="${STEPS}" SEED="${SEED}" TRAIN_BS=32 MINI_BS=16 SAVE_FREQ=5 \
    SELECTIVE_REWARD_WEIGHT="${W}" SELECTIVE_PENALTY_RATIO="${RATIO}" CALL_COST="${CALL_COST}" \
    TOOL_REWARD_WEIGHT=0.0 REWARD_DEBUG=1 \
    TRAIN_FILES="${DATA}/mix_train_tool.parquet" RUN="${RUN}" CKPT_SYNC=0 AUTO_FINISH=0 \
    OUT_DIR="${ROOT}/checkpoints/${RUN}" LOG_DIR="${ROOT}/logs" RES_DIR="${RES}" \
    bash configs/grpo_tool_qwen3_1_7b.sh || die "训练失败，看 ${LOG}"
grep -oE '\[reward-debug\][^\n]*|penalty_ratio=[0-9.]+' "${LOG}" | head -2

# 合并成 HF
CKPT="${ROOT}/checkpoints/${RUN}/global_step_${STEPS}"
HF="${RES}/hf_${RUN}/global_step_${STEPS}"
say "合并 ${CKPT}/actor → ${HF}"
PYTHONPATH="${REPO}/src" "${VENV}/bin/python" -m verl.model_merger merge \
  --backend fsdp --local_dir "${CKPT}/actor" --target_dir "${HF}" 2>&1 | tail -3
[ -f "${HF}/model.safetensors" ] || die "合并失败"
du -sh "${HF}"

# 两格评测（musttool 200 是判据所在；GSM8K 用来看有没有掉）
eval_cell() { # $1=名字 $2=data $3=dataset
  say "评测 $1"
  cd "${REPO}"
  PATH="${VENV}/bin:${PATH}" "${VENV}/bin/python" scripts/eval_react.py \
    --data "$2" --dataset "$3" --model "${HF}" \
    --max-turns 4 --max-tokens 2048 --max-model-len 8192 \
    --prompt-variant default --gpu-memory-utilization 0.85 \
    --out "${RES}/$1.jsonl" 2>&1 | tail -3
}
eval_cell musttool_default "${ROOT}/data/datasets/musttool.jsonl" gsm8k
eval_cell gsm8k_full "${DATA}/gsm8k_test.parquet" gsm8k

say "完成。产物：${HF}、${RES}/*.jsonl"
say "别忘了：bash scripts/cloud/pull.sh 把权重和明细拉回本地，然后关机"
