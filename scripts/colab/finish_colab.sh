#!/usr/bin/env bash
# Colab：把 FSDP checkpoint 合并成 HF 权重并同步到 Drive（Day 31）。
#
#   bash /content/agentic_rl/scripts/colab/finish_colab.sh            # 合并最新的
#   bash /content/agentic_rl/scripts/colab/finish_colab.sh global_step_120
#
# 合并要 2 份模型的内存（1.7B ≈ 7GB），Colab 机器够；合并出来的 HF 目录 3.4GB，
# 直接放 Drive 供下次会话（切 L4）评测用，也可以拉回本地。
set -euo pipefail

VENV=${VENV:-/content/venv}
if [ -x "${VENV}/bin/python" ]; then
  export PATH="${VENV}/bin:${PATH}"
  export PYTHON="${VENV}/bin/python"
fi

ROOT=${ROOT:-/content/agentic_rl}
RUN=${RUN:-grpo_tool}
CKPT_DIR=${CKPT_DIR:-/content/checkpoints/${RUN}}
BASE_MODEL=${BASE_MODEL:-/content/models/Qwen3-1.7B}
OUT_DIR=${OUT_DIR:-/content/results/hf_${RUN}}
DRIVE=${DRIVE:-/content/drive/MyDrive/agentic_rl}
WANT=${1:-}

cd "${ROOT}"

# 若本地没有 checkpoint 但 Drive 里有，支持直接从 Drive 的备份目录合并
if ! ls -d "${CKPT_DIR}"/global_step_* >/dev/null 2>&1 && \
   ls -d "${DRIVE}/checkpoints/${RUN}"/global_step_* >/dev/null 2>&1; then
  echo "== 本地 ${CKPT_DIR} 为空，改用 Drive 上的 ${DRIVE}/checkpoints/${RUN} =="
  CKPT_DIR="${DRIVE}/checkpoints/${RUN}"
fi

if [ -n "${WANT}" ]; then
  LAST="${CKPT_DIR}/${WANT}"
else
  LAST=$(ls -d "${CKPT_DIR}"/global_step_* 2>/dev/null | sort -V | tail -1 || true)
fi
[ -n "${LAST}" ] && [ -d "${LAST}" ] || { echo "!! ${CKPT_DIR} 下没有找到 checkpoint ${WANT}"; exit 1; }

NAME=$(basename "${LAST}")
HF_DIR="${OUT_DIR}/${NAME}"
mkdir -p "${HF_DIR}"

if [ ! -f "${HF_DIR}/config.json" ]; then
  echo "== [$(date '+%H:%M:%S')] 合并 ${NAME}（FSDP → HF）=="
  python -m verl.model_merger merge --backend fsdp \
    --local_dir "${LAST}/actor" --target_dir "${HF_DIR}"
fi

# 合并出来的目录只有权重，tokenizer 从基座拷
for f in tokenizer.json tokenizer_config.json vocab.json merges.txt generation_config.json \
         chat_template.jinja; do
  [ -f "${BASE_MODEL}/${f}" ] && cp -n "${BASE_MODEL}/${f}" "${HF_DIR}/" 2>/dev/null || true
done

SIZE=$(du -sh "${HF_DIR}" | cut -f1)
echo "== 完成：${HF_DIR}（${SIZE}）=="

if [ -d "${DRIVE}" ]; then
  mkdir -p "${DRIVE}/hf"
  echo "== [$(date '+%H:%M:%S')] 同步到 Drive（3.4GB，约 1–3 分钟）=="
  rsync -a --timeout=600 "${HF_DIR}" "${DRIVE}/hf/" && echo "已同步：${DRIVE}/hf/${NAME}"
else
  echo "(没有挂载 Drive，跳过同步)"
fi

echo "下一步："
echo "  bash ${ROOT}/scripts/colab/eval_colab.sh tool gsm8k ${NAME}"
echo "  bash ${ROOT}/scripts/colab/eval_colab.sh tool math ${NAME}"
