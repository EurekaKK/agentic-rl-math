#!/usr/bin/env bash
# 训练结束后批量评测 checkpoint，回答「跑到多少步开始变好/开始过拟合」。
#
#   bash scripts/cloud/eval_sweep.sh
#
# 输出：
#   ${RES}/sweep/global_step_XXX_gsm8k.jsonl   明细（可重判）
#   ${RES}/sweep.csv                          一行一个 checkpoint：步数、GSM8K 准确率、截断率
#
# 每个 checkpoint 默认只跑 GSM8K 的前 200 题（LOW_COST=1 的 100 题），
# 目的是看趋势而不是报最终数字；最终数字用最后一个 checkpoint 跑全量。
set -euo pipefail

ROOT=${ROOT:-/root}
VENV=${VENV:-${ROOT}/verl/.venv}
REPO=${REPO:-${ROOT}/agentic_rl}
DATA=${DATA:-${ROOT}/data/datasets}
CKPT_DIR=${CKPT_DIR:-${ROOT}/checkpoints/grpo_reasoning}
RES=${RES:-${ROOT}/results}
LIMIT=${LIMIT:-200}
cd "${REPO}"

export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export PYTHONUNBUFFERED=1
mkdir -p "${RES}/sweep"

SWEEP_CSV="${RES}/sweep.csv"
[ -f "${SWEEP_CSV}" ] || echo "checkpoint,steps,acc,truncated" > "${SWEEP_CSV}"

# 按步数排序（global_step_50 < global_step_100 < ...）
CKPTS=$(ls -d "${CKPT_DIR}"/global_step_* 2>/dev/null | sort -V || true)
if [ -z "${CKPTS}" ]; then
  echo "!! ${CKPT_DIR} 下没有 global_step_*，训练还没存过 checkpoint？"
  exit 1
fi

for ckpt in ${CKPTS}; do
  steps=$(basename "${ckpt}" | sed 's/global_step_//')
  out="${RES}/sweep/step_${steps}_gsm8k.jsonl"
  [ -f "${out}" ] && { echo "跳过 ${steps}（已有结果）"; continue; }

  echo "== 评测 ${ckpt}（GSM8K 前 ${LIMIT} 题）=="
  "${VENV}/bin/python" scripts/eval_zeroshot.py \
    --data "${DATA}/gsm8k_test.parquet" --dataset gsm8k \
    --model "${ckpt}" --limit "${LIMIT}" --out "${out}" \
    2>&1 | tee "${RES}/sweep/step_${steps}.log" | tail -2

  line=$(grep -h "zero-shot CoT" "${RES}/sweep/step_${steps}.log" | tail -1 || true)
  acc=$(echo "${line}" | sed -n 's/.*acc=\([0-9.]*%\).*/\1/p')
  trunc=$(echo "${line}" | sed -n 's/.*truncated=\([0-9]*\).*/\1/p')
  echo "${ckpt},${steps},${acc:-NA},${trunc:-NA}" >> "${SWEEP_CSV}"
done

echo "==================== sweep 完成，结果在 ${SWEEP_CSV} ===================="
cat "${SWEEP_CSV}"

# 最后一个 checkpoint 跑全量（报数用；FULL_FINAL=0 可以跳过省时间）
if [ "${FULL_FINAL:-1}" = "1" ]; then
  last=$(echo "${CKPTS}" | tail -1)
  for spec in "gsm8k:${DATA}/gsm8k_test.parquet:" "math:${DATA}/math500_test.jsonl:"; do
    ds=${spec%%:*}
    file=${spec#*:}; file=${file%:}
    echo "== 全量评测 ${last}（${ds}）=="
    "${VENV}/bin/python" scripts/eval_zeroshot.py \
      --data "${file}" --dataset "${ds}" --model "${last}" \
      --out "${RES}/final_${ds}.jsonl" 2>&1 | tee "${RES}/final_${ds}.log" | tail -2
  done
fi
