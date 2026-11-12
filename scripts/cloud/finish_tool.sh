#!/usr/bin/env bash
# Day 31：训练结束后自动收尾——合并 FSDP checkpoint → 带工具全量评测。
#
#   bash scripts/cloud/finish_tool.sh
#
# 注意：带工具训练的模型必须**带着工具评测**（eval_react.py），不能像纯推理那样
# 跑 zero-shot CoT，否则模型学会的 <tool_call> 无处可发。
set -euo pipefail

ROOT=${ROOT:-/root}
VENV=${VENV:-${ROOT}/venv}
REPO=${REPO:-${ROOT}/agentic_rl}
DATA=${DATA:-${ROOT}/data/datasets}
CKPT_DIR=${CKPT_DIR:-${ROOT}/checkpoints/grpo_tool}
BASE_MODEL=${BASE_MODEL:-${ROOT}/data/models/Qwen3-1.7B}
RES=${RES:-${ROOT}/results}
SESSION=${SESSION:-grpo_tool}
MAX_TURNS=${MAX_TURNS:-4}
mkdir -p "${RES}/hf_tool"
cd "${REPO}"
export PATH="${VENV}/bin:${PATH}"
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export PYTHONUNBUFFERED=1

echo "== 等训练结束（tmux ${SESSION}）=="
while tmux has-session -t "${SESSION}" 2>/dev/null; do
  sleep 120
done

LAST=$(ls -d "${CKPT_DIR}"/global_step_* 2>/dev/null | sort -V | tail -1 || true)
if [ -z "${LAST}" ]; then
  echo "!! ${CKPT_DIR} 下没有 checkpoint，无法评测"
  exit 1
fi
NAME=$(basename "${LAST}")
HF_DIR="${RES}/hf_tool/${NAME}"

if [ ! -f "${HF_DIR}/config.json" ]; then
  echo "== 合并 ${NAME} → ${HF_DIR} =="
  "${VENV}/bin/python" -m verl.model_merger merge --backend fsdp \
    --local_dir "${LAST}/actor" --target_dir "${HF_DIR}" \
    >> "${RES}/merge_tool_${NAME}.log" 2>&1
fi
for f in tokenizer.json tokenizer_config.json vocab.json merges.txt generation_config.json; do
  [ -f "${HF_DIR}/${f}" ] || cp -n "${BASE_MODEL}/${f}" "${HF_DIR}/" 2>/dev/null || true
done

for spec in "gsm8k:${DATA}/gsm8k_test.parquet" "math:${DATA}/math500_test.jsonl"; do
  ds=${spec%%:*}; file=${spec#*:}
  echo "== 带工具全量评测 ${NAME}（${ds}）=="
  "${VENV}/bin/python" scripts/eval_react.py \
    --data "${file}" --dataset "${ds}" \
    --model "${HF_DIR}" --max-turns "${MAX_TURNS}" \
    --out "${RES}/tool_final_${ds}.jsonl" \
    2>&1 | tee "${RES}/tool_final_${ds}.log" | tail -3
  grep -h "^acc=" "${RES}/tool_final_${ds}.log" | tail -1 \
    | sed "s/^/${NAME} ${ds} /" >> "${RES}/summary_day31.txt" || true
done

touch "${ROOT}/logs/finish_tool.done"
echo "收尾完成：${RES}/tool_final_gsm8k.jsonl / tool_final_math.jsonl"
