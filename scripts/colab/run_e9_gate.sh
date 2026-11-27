#!/usr/bin/env bash
# Day 42 上机批次（2026-11-26）：Day 41 之后的四个「只评测、不训练」的对照。
#
#   bash scripts/colab/run_e9_gate.sh                        # 只跑 base 侧的格子（不需要 checkpoint）
#   CKPT=global_step_140 bash scripts/colab/run_e9_gate.sh   # 加上主方法的正式数字
#
# 为什么是这几个格子（详见 notes/day42.md）：
#
#   A  新 ckpt + **训练同口径的 default prompt** + GSM8K 全量 1319
#      —— 这才是主方法的正式数字，对 baseline 1 的 46.0%（同一份 base、同一段 prompt）比。
#      Day 41 只测了 cot_first 口径的 61.9%，而模型是用 default prompt 训出来的，两者不可比。
#   B  同上，MATH-500（对 baseline 1 的 38.8%）
#   C  base + family_hint + musttool 200          —— P1 的对照：换 prompt 会不会改调用率
#   D  新 ckpt + family_hint + musttool 200       —— P1 的靶子（default prompt 下是 98.0% / 调用率 1.00）
#   E  重复 A 两次                                 —— E2 方差底，判 ±2.6 / ±4.4 这类结论能不能写
#
# 全部 greedy、全部走 eval_colab.sh（TAG 区分输出名，不会覆盖已有明细）。
# 成本：A+B ≈ 0.6 CU，C+D ≈ 0.04 CU，E ≈ 0.6 CU，合计约 1.2 CU（A100 上约 1–1.5 h）。
set -euo pipefail

ROOT=${ROOT:-/content/agentic_rl}
EVAL=${EVAL:-${ROOT}/scripts/colab/eval_colab.sh}
RES=${RES:-/content/results}
# 新 ckpt 的名字；留空就跳过所有需要权重的格子
CKPT=${CKPT:-}
# 重跑次数（E2 方差底）。设 0 可以跳过，只看 A–D。
REPEATS=${REPEATS:-2}
# 自建题集：musttool 200 题
MUSTTOOL=${MUSTTOOL:-${ROOT}/data/datasets/musttool.jsonl}
MUSTTOOL_TOKENS=${MUSTTOOL_TOKENS:-2048}

mkdir -p "${RES}"
[ -x "${ROOT}/scripts/colab/eval_colab.sh" ] || EVAL="bash ${EVAL}"

summarize() {
  echo
  echo "==================== 批次小结 ($(date '+%F %T')) ===================="
  if [ -f "${RES}/summary_colab.txt" ]; then
    tail -n 20 "${RES}/summary_colab.txt"
  else
    echo "!! 没有 ${RES}/summary_colab.txt，说明一格子都没跑完"
  fi
  echo "---------------------------------------------------------------"
  echo "必读两项（Day 41 的失败模式）："
  echo "  * 调用率：easy / big_mul 是否仍接近 1.00（过度调用没被压下来）"
  echo "  * 家族拆分：musttool 用 id 前缀分家族，不要用文本分类器"
}

echo "== 批次开始：CKPT=${CKPT:-<跳过权重格>} REPEATS=${REPEATS} =="

if [ -n "${CKPT}" ]; then
  echo
  echo "== [A] 新 ckpt + default prompt + GSM8K 全量（主方法正式数字）=="
  TAG=_day42A bash "${EVAL}" react_ckpt gsm8k "${CKPT}"

  echo
  echo "== [B] 新 ckpt + default prompt + MATH-500 =="
  TAG=_day42B bash "${EVAL}" react_ckpt math "${CKPT}"
else
  echo
  echo "== [A][B] 跳过：没有给 CKPT =="
fi

echo
echo "== [C] base + family_hint + musttool 200（P1 对照）=="
PROMPT_VARIANT=family_hint MAX_TOKENS="${MUSTTOOL_TOKENS}" DATA_FILE="${MUSTTOOL}" \
  TAG=_day42C bash "${EVAL}" react gsm8k

if [ -n "${CKPT}" ]; then
  echo
  echo "== [D] 新 ckpt + family_hint + musttool 200（P1 靶子）=="
  PROMPT_VARIANT=family_hint MAX_TOKENS="${MUSTTOOL_TOKENS}" DATA_FILE="${MUSTTOOL}" \
    TAG=_day42D bash "${EVAL}" react_ckpt gsm8k "${CKPT}"
else
  echo
  echo "== [D] 跳过：没有给 CKPT =="
fi

if [ "${REPEATS}" -gt 0 ] && [ -n "${CKPT}" ]; then
  for i in $(seq 1 "${REPEATS}"); do
    echo
    echo "== [E${i}] 方差底：重复 A（第 ${i}/${REPEATS} 次）=="
    TAG="_day42E${i}" bash "${EVAL}" react_ckpt gsm8k "${CKPT}"
  done
fi

summarize
