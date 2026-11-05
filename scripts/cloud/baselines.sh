#!/usr/bin/env bash
# 云端会话的第二步：跑三个 baseline 里本地做不了的两个。
#
#   bash scripts/cloud/baselines.sh
#
#   baseline 0：zero-shot CoT（GSM8K test 全量 + MATH-500）
#   baseline 1：ReAct prompt Agent，先用 20 题确认工具调用率，再跑全量 GSM8K
#
# 结果写到 ${RES}，一行汇总同时追加到 ${RES}/summary.txt，方便直接抄进 PLAN 的结果表。
set -euo pipefail

ROOT=${ROOT:-/root}
VENV=${VENV:-${ROOT}/verl/.venv}
REPO=${REPO:-${ROOT}/agentic_rl}
MODEL=${MODEL:-${ROOT}/data/models/Qwen3-1.7B}
DATASETS=${DATASETS:-${ROOT}/data/datasets}
RES=${RES:-${ROOT}/results}
mkdir -p "${RES}"
cd "${REPO}"

export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export PYTHONUNBUFFERED=1

run() {  # run <name> <command...>
  local name=$1; shift
  echo "==================== ${name} $(date '+%T') ===================="
  "$@" 2>&1 | tee "${RES}/${name}.log" | tail -3
  grep -hE "acc=" "${RES}/${name}.log" | tail -1 >> "${RES}/summary.txt" || true
}

run zeroshot_gsm8k "${VENV}/bin/python" scripts/eval_zeroshot.py \
  --data "${DATASETS}/gsm8k_test.parquet" --dataset gsm8k \
  --model "${MODEL}" --out "${RES}/zeroshot_gsm8k.jsonl"

run zeroshot_math "${VENV}/bin/python" scripts/eval_zeroshot.py \
  --data "${DATASETS}/math500_test.jsonl" --dataset math \
  --model "${MODEL}" --out "${RES}/zeroshot_math.jsonl"

# 先 20 题验证 tools= 渲染能不能让模型发起工具调用；调用率是 0 就先停下来查，
# 别直接烧全量（Day 20 的教训：纯文本 prompt 下 1.7B 一次都不调）。
run react_val "${VENV}/bin/python" scripts/eval_react.py \
  --data "${DATASETS}/gsm8k_test.parquet" --dataset gsm8k \
  --model "${MODEL}" --limit 20 --max-turns 3 \
  --out "${RES}/react_val20.jsonl"

CALLS=$(grep -oP 'tool_calls=\K[0-9.]+' "${RES}/summary.txt" | tail -1 || echo 0)
if [ "${CALLS}" = "0.00" ] || [ "${CALLS}" = "0" ]; then
  echo "!! 工具调用率是 0，先别跑全量：检查 tools= 渲染和 system prompt"
  exit 1
fi

run react_gsm8k "${VENV}/bin/python" scripts/eval_react.py \
  --data "${DATASETS}/gsm8k_test.parquet" --dataset gsm8k \
  --model "${MODEL}" --max-turns 3 \
  --out "${RES}/react_gsm8k.jsonl"

echo "==================== baselines 完成 $(date '+%T') ===================="
cat "${RES}/summary.txt"
