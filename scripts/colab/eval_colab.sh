#!/usr/bin/env bash
# Colab：评测（baseline 0/1 和训练后的模型都在这里跑，切 L4 24G 就够）。
#
#   bash eval_colab.sh zeroshot gsm8k               # baseline 0：zero-shot CoT
#   bash eval_colab.sh react gsm8k                  # baseline 1：prompt ReAct Agent（带工具）
#   bash eval_colab.sh react math
#   bash eval_colab.sh tool gsm8k global_step_120   # 带工具训练后的模型（先跑 finish_colab.sh）
#   bash eval_colab.sh tool math global_step_120
#
# 全部输出到 /content/results/，并同步一份到 Drive。一次全量评测在 L4 上约 1 CU。
set -euo pipefail

VENV=${VENV:-/content/venv}
if [ -x "${VENV}/bin/python" ]; then
  export PATH="${VENV}/bin:${PATH}"
  export PYTHON="${VENV}/bin/python"
fi

ROOT=${ROOT:-/content/agentic_rl}
DATA=${DATA:-${ROOT}/data/datasets}
BASE_MODEL=${BASE_MODEL:-/content/models/Qwen3-1.7B}
RES=${RES:-/content/results}
DRIVE=${DRIVE:-/content/drive/MyDrive/agentic_rl}
GPU_MEM=${GPU_MEM:-0.85}
MAX_TURNS=${MAX_TURNS:-4}
MAX_TOKENS=${MAX_TOKENS:-}
# S1.5：只改 system prompt 的消融（default / plan_first / selective）
PROMPT_VARIANT=${PROMPT_VARIANT:-default}
# 多轮上下文上限：4096 会被一条长轨迹打挂（见 scripts/eval_react.py 的注释）
MAX_MODEL_LEN=${MAX_MODEL_LEN:-8192}
# S1.7：TOOL_SCHEMA=off 时不注入 tools=（schema 消失，但仍能凭 <tool_call> 文本调用）
TOOL_SCHEMA=${TOOL_SCHEMA:-on}
# TAG：额外后缀。E1 换题集、E2 重复跑、E3 补格子时必须靠它区分，
# 否则会覆盖已有的主实验明细（这份脚本以前就踩过覆盖的坑）。
TAG=${TAG:-}
# 精度：auto 交给脚本判断（Turing 卡上 bf16 会报错或极慢，用 float16 更稳）
DTYPE=${DTYPE:-auto}
DATA_FILE=${DATA_FILE:-}
LIMIT=${LIMIT:-}
# 输出名默认只带数据集和 checkpoint。MAX_TURNS/MAX_TOKENS 与主实验口径不同时必须加后缀，
# 否则 S1 干预评测（--max-turns 1）会直接覆盖 Day 33 的 step140 明细（2026-11-20 发现）。
OUT_TAG=${OUT_TAG:-}
[ "${MAX_TURNS}" = "4" ] || OUT_TAG="${OUT_TAG}_turns${MAX_TURNS}"
[ -z "${MAX_TOKENS}" ] || OUT_TAG="${OUT_TAG}_tok${MAX_TOKENS}"
[ "${PROMPT_VARIANT}" = "default" ] || OUT_TAG="${OUT_TAG}_${PROMPT_VARIANT}"
[ "${TOOL_SCHEMA}" = "on" ] || OUT_TAG="${OUT_TAG}_noschema"
OUT_TAG="${OUT_TAG}${TAG}"
HEARTBEAT_SEC=${HEARTBEAT_SEC:-20}

MODE=${1:-}
DATASET=${2:-gsm8k}
CKPT_NAME=${3:-}

case "${DATASET}" in
  gsm8k) FILE="${DATA}/gsm8k_test.parquet" ;;
  math)  FILE="${DATA}/math500_test.jsonl" ;;
  *) echo "用法: $0 {zeroshot|react|tool|zeroshot_ckpt|react_ckpt} {gsm8k|math} [checkpoint]"; exit 1 ;;
esac

# 自建题集时走 gsm8k 的数值判分，不是调用方传入的 DATASET。
# 2026-11-24 实测：E3 误把 DATASET 设成 math，MATH 抽取器读不懂 GSM8K 的 `#### N`，
# 200 条全部判 0（模型答案明明是对的）。这一处修正把那两格救回来。
if [ -n "${DATA_FILE}" ]; then
  FILE="${DATA_FILE}"
  DATASET="gsm8k"
fi

cd "${ROOT}"
mkdir -p "${RES}"
export HF_HOME=/content/hf PYTHONUNBUFFERED=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
# 空数组在 bash 3.2（macOS 自带）的 set -u 下直接展开会报 unbound variable，
# 所以统一用 ${arr[@]+"${arr[@]}"} 的写法，两个 bash 大版本都能跑。
LIMIT_ARG=()
[ -n "${LIMIT}" ] && LIMIT_ARG=(--limit "${LIMIT}")
TOKEN_ARG=()
[ -z "${MAX_TOKENS}" ] || TOKEN_ARG=(--max-tokens "${MAX_TOKENS}")
PROMPT_ARG=(--prompt-variant "${PROMPT_VARIANT}" --max-model-len "${MAX_MODEL_LEN}" --dtype "${DTYPE}")
[ "${TOOL_SCHEMA}" = "on" ] || PROMPT_ARG+=(--no-tool-schema)

run_with_heartbeat() {
  local out=$1
  shift
  echo "== [$(date '+%H:%M:%S')] 开始评测: ${MODE} ${DATASET} ${CKPT_NAME} → ${out}.jsonl =="
  "$@" > "${out}.log" 2>&1 &
  local pid=$!
  while kill -0 "${pid}" 2>/dev/null; do
    sleep "${HEARTBEAT_SEC}" || true
    kill -0 "${pid}" 2>/dev/null || break
    local done_cnt=0
    [ -f "${out}.jsonl" ] && done_cnt=$(wc -l < "${out}.jsonl" | tr -d ' ')
    local last_line
    last_line=$((tail -n 1 "${out}.log" 2>/dev/null || true) | tr '\r' '\n' | tail -1 | cut -c1-90)
    echo "[$(date '+%H:%M:%S')] 评测进行中 (PID=${pid}) | 已完成: ${done_cnt} 题 | ${last_line}"
  done
  local rc=0
  wait "${pid}" || rc=$?
  if [ "${rc}" -ne 0 ]; then
    echo "!! 评测异常退出 (exit=${rc})，${out}.log 最后 40 行："
    tail -n 40 "${out}.log" 2>/dev/null || true
    exit "${rc}"
  fi
  echo "== [$(date '+%H:%M:%S')] 评测完成 =="
  tail -n 6 "${out}.log"
}

run_zeroshot() {
  local model=$1 out=$2
  run_with_heartbeat "${out}" \
    python scripts/eval_zeroshot.py --data "${FILE}" --dataset "${DATASET}" \
      --model "${model}" --gpu-memory-utilization "${GPU_MEM}" \
      --dtype "${DTYPE}" ${TOKEN_ARG[@]+"${TOKEN_ARG[@]}"} ${LIMIT_ARG[@]+"${LIMIT_ARG[@]}"} \
      --out "${out}.jsonl"
}

run_react() {
  local model=$1 out=$2
  run_with_heartbeat "${out}" \
    python scripts/eval_react.py --data "${FILE}" --dataset "${DATASET}" \
      --model "${model}" --max-turns "${MAX_TURNS}" \
      ${TOKEN_ARG[@]+"${TOKEN_ARG[@]}"} ${PROMPT_ARG[@]+"${PROMPT_ARG[@]}"} \
      --gpu-memory-utilization "${GPU_MEM}" ${LIMIT_ARG[@]+"${LIMIT_ARG[@]}"} \
      --out "${out}.jsonl"
}

case "${MODE}" in
  zeroshot) OUT="${RES}/zeroshot_${DATASET}${OUT_TAG}";   run_zeroshot "${BASE_MODEL}" "${OUT}" ;;
  react)    OUT="${RES}/react_${DATASET}${OUT_TAG}";      run_react    "${BASE_MODEL}" "${OUT}" ;;
  tool|zeroshot_ckpt|react_ckpt)
    [ -n "${CKPT_NAME}" ] || { echo "!! ${MODE} 模式要给 checkpoint 名字（如 global_step_120）"; exit 1; }
    MODEL="${RES}/hf_grpo_tool/${CKPT_NAME}"
    # 若新开了 L4 评测会话，本地没有合并后的权重，自动从 Drive 拷到本地 SSD
    if [ ! -f "${MODEL}/config.json" ] && [ -f "${DRIVE}/hf/${CKPT_NAME}/config.json" ]; then
      echo "== 从 Drive 拉取 HF 权重 ${DRIVE}/hf/${CKPT_NAME} 到本地 ${MODEL} =="
      mkdir -p "${RES}/hf_grpo_tool"
      rsync -a --timeout=600 "${DRIVE}/hf/${CKPT_NAME}" "${RES}/hf_grpo_tool/"
    fi
    [ -f "${MODEL}/config.json" ] || { echo "!! 找不到 ${MODEL}（且 Drive 无备份），先跑 finish_colab.sh"; exit 1; }
    case "${MODE}" in
      # 同一份权重、换成纯 CoT prompt（不带工具）——这才是"无工具"这个自变量。
      # 用 MAX_TURNS=1 冒充"禁止调工具"是错的（2026-11-20 实测：模型照样发起调用、
      # observation 回不来，GSM8K 只剩 19.1%，量到的是截断的 ReAct 而不是无工具 CoT）。
      zeroshot_ckpt) OUT="${RES}/cot_notool_${DATASET}_${CKPT_NAME}${OUT_TAG}"; run_zeroshot "${MODEL}" "${OUT}" ;;
      react_ckpt)    OUT="${RES}/react_ckpt_${DATASET}_${CKPT_NAME}${OUT_TAG}"; run_react "${MODEL}" "${OUT}" ;;
      *)             OUT="${RES}/tool_${DATASET}_${CKPT_NAME}${OUT_TAG}"; run_react "${MODEL}" "${OUT}" ;;
    esac
    ;;
  *) echo "用法: $0 {zeroshot|react|tool|zeroshot_ckpt|react_ckpt} {gsm8k|math} [checkpoint]"; exit 1 ;;
esac

(grep -h "^acc=" "${OUT}.log" 2>/dev/null || true) | tail -1 | sed "s/^/${MODE} ${DATASET} ${CKPT_NAME} /" >> "${RES}/summary_colab.txt" || true
echo "== 累计评测汇总 (${RES}/summary_colab.txt) =="
tail -n 10 "${RES}/summary_colab.txt" 2>/dev/null || true

if [ -d "${DRIVE}" ]; then
  mkdir -p "${DRIVE}/results"
  rsync -a --exclude="hf_*" --timeout=120 "${RES}/" "${DRIVE}/results/"
  echo "已同步到 ${DRIVE}/results"
fi
