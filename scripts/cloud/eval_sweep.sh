#!/usr/bin/env bash
# 训练结束后批量评测 checkpoint，回答「跑到多少步开始变好/开始过拟合」。
#
#   bash scripts/cloud/eval_sweep.sh
#
# verl 存的是 FSDP 分片（actor/ + data.pt，约 21GB），要先合并成 HF 格式再评测：
#   python -m verl.model_merger merge --backend fsdp --local_dir <ckpt> --target_dir <hf>
#
# 输出：
#   ${RES}/sweep/step_XXX_gsm8k.jsonl   明细（可重判）
#   ${RES}/sweep.csv                   一行一个 checkpoint：步数、GSM8K 准确率、截断率
set -euo pipefail

ROOT=${ROOT:-/root}
VENV=${VENV:-${ROOT}/venv}
REPO=${REPO:-${ROOT}/agentic_rl}
DATA=${DATA:-${ROOT}/data/datasets}
CKPT_DIR=${CKPT_DIR:-${ROOT}/checkpoints/grpo_reasoning}
BASE_MODEL=${BASE_MODEL:-${ROOT}/data/models/Qwen3-1.7B}
RES=${RES:-${ROOT}/results}
LIMIT=${LIMIT:-200}
cd "${REPO}"

export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export PYTHONUNBUFFERED=1
mkdir -p "${RES}/sweep" "${RES}/hf"

SWEEP_CSV="${RES}/sweep.csv"
[ -f "${SWEEP_CSV}" ] || echo "checkpoint,steps,acc,truncated" > "${SWEEP_CSV}"

# 训练目录里的 checkpoint + 额外保留的（比如 /root/ckpt_keep/step150）
CKPTS=$(ls -d "${CKPT_DIR}"/global_step_* 2>/dev/null | sort -V || true)
for extra in ${EXTRA_CKPT_DIRS:-}; do
  [ -d "${extra}" ] && CKPTS="${CKPTS} ${extra}"
done
if [ -z "${CKPTS}" ]; then
  echo "!! 没找到 checkpoint"; exit 1
fi

for ckpt in ${CKPTS}; do
  name=$(basename "${ckpt}")
  # 被 rotation 删剩的空壳（12K）直接跳过：没有 actor/ 也没有 config.json
  if [ ! -d "${ckpt}/actor" ] && [ ! -f "${ckpt}/config.json" ]; then
    echo "跳过 ${name}（空壳）"; continue
  fi
  steps=$(echo "${name}" | grep -oE "[0-9]+" | tail -1)
  hf_dir="${RES}/hf/${name}"

  # 1. FSDP → HF（幂等：已经有 config.json 就跳过）
  if [ ! -f "${hf_dir}/config.json" ]; then
    echo "== 合并 ${name} → ${hf_dir} =="
    if ! "${VENV}/bin/python" -m verl.model_merger merge --backend fsdp \
      --local_dir "${ckpt}/actor" --target_dir "${hf_dir}" >> "${RES}/sweep/merge_${name}.log" 2>&1; then
      echo "!! 合并 ${name} 失败，看 ${RES}/sweep/merge_${name}.log"; continue
    fi
  fi
  # 2. 补 tokenizer（合并产物里没有，评测脚本找不到会报错）
  for f in tokenizer.json tokenizer_config.json vocab.json merges.txt \
           generation_config.json; do
    [ -f "${hf_dir}/${f}" ] || cp -n "${BASE_MODEL}/${f}" "${hf_dir}/" 2>/dev/null || true
  done

  out="${RES}/sweep/step_${steps}_gsm8k.jsonl"
  [ -f "${out}" ] && { echo "跳过 ${name}（已有结果）"; continue; }

  echo "== 评测 ${name}（GSM8K 前 ${LIMIT} 题）=="
  "${VENV}/bin/python" scripts/eval_zeroshot.py \
    --data "${DATA}/gsm8k_test.parquet" --dataset gsm8k \
    --model "${hf_dir}" --limit "${LIMIT}" --out "${out}" \
    2>&1 | tee "${RES}/sweep/step_${steps}.log" | tail -2

  line=$(grep -h "zero-shot CoT" "${RES}/sweep/step_${steps}.log" | tail -1 || true)
  acc=$(echo "${line}" | sed -n 's/.*acc=\([0-9.]*%\).*/\1/p')
  trunc=$(echo "${line}" | sed -n 's/.*truncated=\([0-9]*\).*/\1/p')
  echo "${ckpt},${steps},${acc:-NA},${trunc:-NA}" >> "${SWEEP_CSV}"
done

echo "==================== sweep 完成 ===================="
cat "${SWEEP_CSV}"

# 最后一个 checkpoint 跑全量（报数用；FULL_FINAL=0 可跳过）
if [ "${FULL_FINAL:-1}" = "1" ]; then
  # 最终全量评测算在训练目录里步数最大的那个（不看 EXTRA_CKPT_DIRS 追加顺序）
  last=${FINAL_CKPT:-$(ls -d "${CKPT_DIR}"/global_step_* 2>/dev/null | sort -V | tail -1)}
  hf_last="${RES}/hf/$(basename "${last}")"
  for spec in "gsm8k:${DATA}/gsm8k_test.parquet" "math:${DATA}/math500_test.jsonl"; do
    ds=${spec%%:*}; file=${spec#*:}
    echo "== 全量评测 ${hf_last}（${ds}）=="
    "${VENV}/bin/python" scripts/eval_zeroshot.py \
      --data "${file}" --dataset "${ds}" --model "${hf_last}" \
      --out "${RES}/final_${ds}.jsonl" 2>&1 | tee "${RES}/final_${ds}.log" | tail -2
  done
fi
