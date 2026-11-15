#!/usr/bin/env bash
# Colab：评测（baseline 0/1 和训练后的模型都在这里跑，L4 24G 就够）。
#
#   bash eval_colab.sh zeroshot gsm8k       # baseline 0：zero-shot CoT
#   bash eval_colab.sh react gsm8k          # baseline 1：prompt ReAct Agent（带工具）
#   bash eval_colab.sh react math
#   bash eval_colab.sh tool gsm8k global_step_100   # 带工具训练后的模型（先跑 finish_colab.sh）
#   bash eval_colab.sh tool math global_step_100
#
# 全部输出到 /content/results/，并同步一份到 Drive。一次全量评测在 L4 上约 1 CU（¥0.7）。
set -euo pipefail

ROOT=${ROOT:-/content/agentic_rl}
DATA=${DATA:-${ROOT}/data/datasets}
BASE_MODEL=${BASE_MODEL:-/content/models/Qwen3-1.7B}
RES=${RES:-/content/results}
DRIVE=${DRIVE:-/content/drive/MyDrive/agentic_rl}
GPU_MEM=${GPU_MEM:-0.85}
MAX_TURNS=${MAX_TURNS:-4}
LIMIT=${LIMIT:-}

MODE=${1:-}
DATASET=${2:-gsm8k}
CKPT_NAME=${3:-}

case "${DATASET}" in
  gsm8k) FILE="${DATA}/gsm8k_test.parquet" ;;
  math)  FILE="${DATA}/math500_test.jsonl" ;;
  *) echo "用法: $0 {zeroshot|react|tool} {gsm8k|math} [checkpoint]"; exit 1 ;;
esac

cd "${ROOT}"
mkdir -p "${RES}"
export HF_HOME=/content/hf PYTHONUNBUFFERED=1
LIMIT_ARG=()
[ -n "${LIMIT}" ] && LIMIT_ARG=(--limit "${LIMIT}")

run_zeroshot() {
  local model=$1 out=$2
  python scripts/eval_zeroshot.py --data "${FILE}" --dataset "${DATASET}" \
    --model "${model}" --gpu-memory-utilization "${GPU_MEM}" "${LIMIT_ARG[@]}" \
    --out "${out}.jsonl" 2>&1 | tee "${out}.log" | tail -3
}

run_react() {
  local model=$1 out=$2
  python scripts/eval_react.py --data "${FILE}" --dataset "${DATASET}" \
    --model "${model}" --max-turns "${MAX_TURNS}" \
    --gpu-memory-utilization "${GPU_MEM}" "${LIMIT_ARG[@]}" \
    --out "${out}.jsonl" 2>&1 | tee "${out}.log" | tail -3
}

case "${MODE}" in
  zeroshot) OUT="${RES}/zeroshot_${DATASET}";   run_zeroshot "${BASE_MODEL}" "${OUT}" ;;
  react)    OUT="${RES}/react_${DATASET}";      run_react    "${BASE_MODEL}" "${OUT}" ;;
  tool)
    [ -n "${CKPT_NAME}" ] || { echo "!! tool 模式要给 checkpoint 名字（如 global_step_100）"; exit 1; }
    MODEL="${RES}/hf_grpo_tool/${CKPT_NAME}"
    [ -f "${MODEL}/config.json" ] || { echo "!! 没有 ${MODEL}，先跑 finish_colab.sh"; exit 1; }
    OUT="${RES}/tool_${DATASET}_${CKPT_NAME}"; run_react "${MODEL}" "${OUT}"
    ;;
  *) echo "用法: $0 {zeroshot|react|tool} {gsm8k|math} [checkpoint]"; exit 1 ;;
esac

grep -h "^acc=" "${OUT}.log" | tail -1 | sed "s/^/${MODE} ${DATASET} /" >> "${RES}/summary_colab.txt" || true
cat "${RES}/summary_colab.txt" | tail -3

if [ -d "${DRIVE}" ]; then
  mkdir -p "${DRIVE}/results"
  rsync -a --timeout=120 "${RES}/" "${DRIVE}/results/"
  echo "已同步到 ${DRIVE}/results"
fi
