#!/usr/bin/env bash
# 双教师在策略蒸馏（MOPD, Multi-Teacher On-Policy Distillation）云端一键脚本（单卡 48G，~1.5–2h）。
#
# 无需 verl / Ray / TransferQueue，只需 torch + transformers + vllm + pyarrow + sympy。
# 用法（放到 tmux 里跑）：
#   tmux new -d -s mopd "ROOT=/root/autodl-tmp bash /root/autodl-tmp/agentic_rl/scripts/cloud/run_mopd.sh"
set -uo pipefail

ROOT=${ROOT:-/root/autodl-tmp}
REPO=${REPO:-${ROOT}/agentic_rl}
V=${V:-${ROOT}/venv}
DATA=${DATA:-${ROOT}/data/processed}
MODELS=${MODELS:-${ROOT}/data/models}
RUN=${RUN:-mopd_qwen3_1_7b}
STEPS=${STEPS:-40}
BATCH_SIZE=${BATCH_SIZE:-16}
LR=${LR:-2e-5}
KL_MODE=${KL_MODE:-jsd}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-768}

STUDENT=${STUDENT:-${MODELS}/cotfirst_d005}
TEACHER_MATH=${TEACHER_MATH:-${MODELS}/cotfirst_d005}
TEACHER_TOOL=${TEACHER_TOOL:-${MODELS}/ecost_d05}
OUT_MODEL=${OUT_MODEL:-${ROOT}/checkpoints/${RUN}}
RES=${RES:-${ROOT}/results/${RUN}}
LOG=${ROOT}/logs/auto_${RUN}.log

export PATH="${V}/bin:/usr/local/cuda/bin:${PATH}"
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HOME=${HF_HOME:-${ROOT}/hf}
export USE_HUB_KERNELS=${USE_HUB_KERNELS:-0}
export PYTHONUNBUFFERED=1

mkdir -p "${RES}" "${ROOT}/logs" "${OUT_MODEL}"
say() { echo "== [$(date '+%F %T')] $*" | tee -a "${LOG}"; }
die() { say "!! $*"; exit 1; }

[ -f "${STUDENT}/model.safetensors" ] || die "缺少学生起点权重：${STUDENT}"
[ -f "${TEACHER_MATH}/model.safetensors" ] || die "缺少 T_math 权重：${TEACHER_MATH}"
[ -f "${TEACHER_TOOL}/model.safetensors" ] || die "缺少 T_tool 权重：${TEACHER_TOOL}"

say "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
say "STAGE 1/2: 启动双教师 MOPD 训练（RUN=${RUN} STEPS=${STEPS} BS=${BATCH_SIZE} LR=${LR} KL=${KL_MODE}）"

cd "${REPO}"
"${V}/bin/python" scripts/train_mopd.py \
  --student "${STUDENT}" \
  --teacher-math "${TEACHER_MATH}" \
  --teacher-tool "${TEACHER_TOOL}" \
  --gsm "${DATA}/gsm8k_train.parquet" \
  --math "${DATA}/math_train.parquet" \
  --musttool "${ROOT}/data/datasets/musttool.jsonl" \
  --out "${OUT_MODEL}" \
  --steps "${STEPS}" \
  --batch-size "${BATCH_SIZE}" \
  --lr "${LR}" \
  --kl-mode "${KL_MODE}" \
  --max-turns 4 \
  --max-new-tokens "${MAX_NEW_TOKENS}" \
  --max-seq-len 3072 \
  --rollout-temp 0.8 \
  --rollout-top-p 0.95 \
  --student-variant cot_first \
  --teacher-math-variant cot_first \
  --teacher-tool-variant default \
  --probe-every 5 \
  --fp32-master \
  >> "${LOG}" 2>&1 || die "MOPD 训练失败，见 ${LOG}"

[ -f "${OUT_MODEL}/model.safetensors" ] || die "未生成输出权重：${OUT_MODEL}/model.safetensors"
say "训练完成，权重大小 $(du -sh "${OUT_MODEL}" | cut -f1)"

say "STAGE 2/2: 统一 cot_first 口径全量三格评测"
USE_VLLM=0
if "${V}/bin/python" -c "from vllm import LLM" 2>/dev/null; then
  USE_VLLM=1
fi
say "评测后端：$( [ "${USE_VLLM}" = "1" ] && echo vllm || echo hf_batched )"

eval_cell() {
  say "评测 $1"
  cd "${REPO}"
  if [ "${USE_VLLM}" = "1" ]; then
    "${V}/bin/python" scripts/eval_react.py \
      --data "$2" --dataset "$3" --model "${OUT_MODEL}" \
      --max-turns 4 --max-tokens 2048 --max-model-len 8192 \
      --prompt-variant cot_first --gpu-memory-utilization 0.85 \
      --out "${RES}/$1.jsonl" >> "${LOG}" 2>&1 || say "!! 评测 $1 失败"
  else
    "${V}/bin/python" scripts/eval_react_hf.py \
      --data "$2" --dataset "$3" --model "${OUT_MODEL}" \
      --max-turns 4 --max-tokens 2048 --batch-size 48 \
      --prompt-variant cot_first \
      --out "${RES}/$1.jsonl" >> "${LOG}" 2>&1 || say "!! 评测 $1 失败"
  fi
}
eval_cell "musttool_cot_first" "${ROOT}/data/datasets/musttool.jsonl" gsm8k
eval_cell "gsm8k_full_cot_first" "${DATA}/gsm8k_test.parquet" gsm8k
eval_cell "math500_cot_first" "${ROOT}/data/datasets/math500_test.jsonl" math

say "MOPD 全链完成"
echo "MOPD_DONE $(date '+%F %T')" > "${ROOT}/logs/MOPD_DONE_${RUN}"
