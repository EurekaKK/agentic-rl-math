#!/usr/bin/env bash
# Day 31：用统一后的工具 prompt 重跑 baseline 1（ReAct prompt Agent）。
#
#   bash /root/agentic_rl/scripts/cloud/baseline1.sh
#
# 和 Day 20 的 56.0% 相比有两处变化：system prompt 加了「每次调用独立进程」、工具 schema
# 统一成 PYTHON_TOOL_SCHEMA 一份来源。另外 --max-turns 从 3 改成 4，和训练的
# max_assistant_turns=4 对齐。旧结果会被改名保留，不直接覆盖。
set -euo pipefail

ROOT=${ROOT:-/root}
VENV=${VENV:-${ROOT}/venv}
REPO=${REPO:-${ROOT}/agentic_rl}
MODEL=${MODEL:-${ROOT}/data/models/Qwen3-1.7B}
DATASETS=${DATASETS:-${ROOT}/data/datasets}
RES=${RES:-${ROOT}/results}
MAX_TURNS=${MAX_TURNS:-4}
mkdir -p "${RES}"
cd "${REPO}"
export PATH="${VENV}/bin:${PATH}"
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export PYTHONUNBUFFERED=1

if [ -f "${RES}/react_gsm8k.jsonl" ]; then
  mv "${RES}/react_gsm8k.jsonl" "${RES}/react_gsm8k_oldprompt.jsonl"
  echo "旧结果已改名为 react_gsm8k_oldprompt.jsonl"
fi

echo "== 20 题验证调用率 =="
"${VENV}/bin/python" scripts/eval_react.py \
  --data "${DATASETS}/gsm8k_test.parquet" --dataset gsm8k \
  --model "${MODEL}" --limit 20 --max-turns "${MAX_TURNS}" \
  --out "${RES}/react_val20.jsonl" 2>&1 | tee "${RES}/react_val20.log" | tail -3

CALLS=$(grep -oE "tool_calls=[0-9.]+" "${RES}/react_val20.log" | tail -1 | cut -d= -f2 || echo 0)
if [ "${CALLS}" = "0.00" ] || [ -z "${CALLS}" ]; then
  echo "!! 20 题里一次工具都没调，先别跑全量"
  exit 1
fi

echo "== 全量 GSM8K（max-turns=${MAX_TURNS}）=="
"${VENV}/bin/python" scripts/eval_react.py \
  --data "${DATASETS}/gsm8k_test.parquet" --dataset gsm8k \
  --model "${MODEL}" --max-turns "${MAX_TURNS}" \
  --out "${RES}/react_gsm8k.jsonl" 2>&1 | tee "${RES}/react_gsm8k.log" | tail -3

grep -hE "^acc=" "${RES}/react_gsm8k.log" | tail -1 | tee -a "${RES}/summary_day31.txt" || \
  echo "!! 没抓到 acc 汇总行，看 ${RES}/react_gsm8k.log"
