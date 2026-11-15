#!/usr/bin/env bash
# Colab：带工具 GRPO 训练（单卡 A100 80G，Day 31）。
#
#   bash /content/agentic_rl/scripts/colab/train_colab.sh
#   STEPS=2 SAVE_FREQ=1 bash .../train_colab.sh      # 冒烟：只验链路，不追求效果
#
# 设计取舍：
#   - **TRAIN_BS 默认 32**：和 baseline 2（纯推理 GRPO）同口径，四组对比才干净。
#     智星云单卡只有 48G 内存，那边得降到 16；Colab A100 有 83G 内存，不用妥协。
#   - **SAVE_FREQ 默认 25**：Colab 会话随时可能被回收，每 25 步存一次，损失上限可控。
#   - **CKPT_SYNC=1**：后台每 5 分钟把 checkpoint/日志同步到 Drive，会话断了也不至于全丢。
#   - 冒烟一定要跑 `STEPS=2 SAVE_FREQ=1`：验证「能存出 checkpoint」比验证 loss 重要得多。
set -euo pipefail

ROOT=${ROOT:-/content/agentic_rl}
RUN=${RUN:-grpo_tool}
STEPS=${STEPS:-120}
TRAIN_BS=${TRAIN_BS:-32}
MINI_BS=${MINI_BS:-16}
GPU_MEM=${GPU_MEM:-0.35}
SAVE_FREQ=${SAVE_FREQ:-25}
MAX_RESPONSE=${MAX_RESPONSE:-3072}
OUT_DIR=${OUT_DIR:-/content/checkpoints/${RUN}}
LOG=${LOG:-/content/logs/train_${RUN}.log}
DUMP=${DUMP_DIR:-/content/results/rollout_dumps}
DRIVE=${DRIVE:-/content/drive/MyDrive/agentic_rl}
CKPT_SYNC=${CKPT_SYNC:-1}

mkdir -p "${OUT_DIR}" /content/logs "${DUMP}" "${ROOT}/results"
cd "${ROOT}"
export HF_HOME=/content/hf
export PYTHONUNBUFFERED=1
# Ray 自己的 OOM killer 会在加载模型时误杀 actor；真正的内存问题让内核暴露出来
export RAY_memory_monitor_refresh_ms=0
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
export TORCHELASTIC_USE_AGENT_STORE=False
export USE_LIBUV=0

echo "== 环境 =="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
free -g | head -2
echo "STEPS=${STEPS} TRAIN_BS=${TRAIN_BS} GPU_MEM=${GPU_MEM} SAVE_FREQ=${SAVE_FREQ} OUT=${OUT_DIR}"

if [ "${CKPT_SYNC}" = "1" ] && [ -d /content/drive/MyDrive ]; then
  mkdir -p "${DRIVE}/checkpoints" "${DRIVE}/logs" "${DRIVE}/results"
  # 会话断了最多丢 5 分钟；rsync 只传增量
  nohup bash -c "while true; do
      rsync -a --timeout=120 '${OUT_DIR}' '${DRIVE}/checkpoints/' 2>/dev/null
      rsync -a --timeout=120 /content/logs/ '${DRIVE}/logs/' 2>/dev/null
      rsync -a --timeout=120 /content/results/ '${DRIVE}/results/' 2>/dev/null
      sleep 300
    done" > /content/logs/ckpt_sync.log 2>&1 &
  echo "后台同步已启动（每 5 分钟 → ${DRIVE}）"
fi

echo "== 训练 =="
STEPS="${STEPS}" TRAIN_BS="${TRAIN_BS}" MINI_BS="${MINI_BS}" \
NGPU=1 TP=1 ROLLOUT_GPU_MEM="${GPU_MEM}" \
OUT_DIR="${OUT_DIR}" MAX_RESPONSE="${MAX_RESPONSE}" SAVE_FREQ="${SAVE_FREQ}" \
DUMP_DIR="${DUMP}" \
  bash configs/grpo_tool_qwen3_1_7b.sh 2>&1 | tee "${LOG}"

echo "== 训练结束 =="
ls -d "${OUT_DIR}"/global_step_* 2>/dev/null | sort -V | tail -3 || echo "!! 没有 checkpoint"
echo "下一步：bash ${ROOT}/scripts/colab/finish_colab.sh   （合并 HF 权重 + 评测）"
