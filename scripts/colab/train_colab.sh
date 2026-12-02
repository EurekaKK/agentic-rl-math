#!/usr/bin/env bash
# Colab：带工具 GRPO 训练（单卡 A100 40G/80G 自适应 + setsid 防断连 + 看门狗心跳，Day 31）。
#
#   # 1. 冒烟（2 步，独立目录 grpo_tool_smoke，开 mask-debug 和轨迹 dump）：
#   RUN=grpo_tool_smoke STEPS=2 SAVE_FREQ=1 MASK_DEBUG=1 \
#     DUMP_DIR=/content/results/rollout_dumps_smoke \
#     bash /content/agentic_rl/scripts/colab/train_colab.sh
#
#   # 2. 正式训练（120 步，TRAIN_BS=32 与 baseline 2 同口径，跑完自动合并 HF 权重存 Drive）：
#   STEPS=120 TRAIN_BS=32 SAVE_FREQ=25 \
#     bash /content/agentic_rl/scripts/colab/train_colab.sh
#
# 稳定性设计：
#   - setsid 脱离会话：训练进程不挂在 Jupyter Cell 的 WebSocket 下，浏览器闪断/刷新不杀进程；
#     断连重连后再次运行本脚本会自动检测到存活 PID 并无缝附着监控，不会重复启动抢显存。
#   - 30 秒轻量心跳：既避免 `| tail` 全程 0 输出触发 Colab 空闲回收，也避免原始日志刷爆浏览器内存。
#   - 真实退出码透传：训练进程退出码写入 .rc 文件，崩了当场打印最后 60 行日志并 exit 非零。
#   - 40G/80G A100 自适应：显存 <60GB 时自动设 GPU_MEM=0.25 + REF_OFFLOAD=true，保住 TRAIN_BS=32。
#   - 按需同步 checkpoint：仅在 latest_checkpointed_iteration.txt 更新（写完完整 step）时同步到 Drive，
#     且 Drive 上只保留最新 1 个 21GB FSDP 分片，不跟训练抢 I/O、不撑爆云盘。
set -euo pipefail

VENV=${VENV:-/content/venv}
if [ -x "${VENV}/bin/python" ]; then
  export PATH="${VENV}/bin:${PATH}"
  export PYTHON="${VENV}/bin/python"
fi

ROOT=${ROOT:-/content/agentic_rl}
export MODEL=${MODEL:-/content/models/Qwen3-1.7B}
export DATA_DIR=${DATA_DIR:-${ROOT}/data/processed}
RUN=${RUN:-grpo_tool}
STEPS=${STEPS:-120}
SEED=${SEED:-1}
TRAIN_BS=${TRAIN_BS:-32}
MINI_BS=${MINI_BS:-16}
SAVE_FREQ=${SAVE_FREQ:-25}
MAX_RESPONSE=${MAX_RESPONSE:-3072}
# Day 34 消融：工具奖励权重（0.0 = 主实验口径；0.1/0.2 = 塑形组）
TOOL_REWARD_WEIGHT=${TOOL_REWARD_WEIGHT:-0.0}
# 选择性调用奖励（2026-11-24）：该调没调 −w，不该调却调了 −w×SELECTIVE_PENALTY_RATIO
SELECTIVE_REWARD_WEIGHT=${SELECTIVE_REWARD_WEIGHT:-0.0}
# E8（2026-11-26）：0.25 = 旧口径（w/4），1.0 = 对称惩罚
SELECTIVE_PENALTY_RATIO=${SELECTIVE_PENALTY_RATIO:-0.25}
CALL_COST=${CALL_COST:-0.0}
TRAIN_FILES=${TRAIN_FILES:-}
OUT_DIR=${OUT_DIR:-/content/checkpoints/${RUN}}
LOG_DIR=${LOG_DIR:-/content/logs}
RES_DIR=${RES_DIR:-/content/results}
LOG=${LOG:-${LOG_DIR}/train_${RUN}.log}
PID_FILE=${PID_FILE:-${LOG_DIR}/train_${RUN}.pid}
RC_FILE=${RC_FILE:-${LOG_DIR}/train_${RUN}.rc}
# 默认不开 rollout 文本 dump（正式训练省 I/O）；冒烟时显式传 DUMP_DIR
DUMP=${DUMP_DIR:-}
DRIVE=${DRIVE:-/content/drive/MyDrive/agentic_rl}
CKPT_SYNC=${CKPT_SYNC:-1}
RESUME_FROM_DRIVE=${RESUME_FROM_DRIVE:-1}
AUTO_FINISH=${AUTO_FINISH:-1}
HEARTBEAT_SEC=${HEARTBEAT_SEC:-30}
TRAIN_SCRIPT=${TRAIN_SCRIPT:-${ROOT}/configs/grpo_tool_qwen3_1_7b.sh}

mkdir -p "${OUT_DIR}" "${LOG_DIR}" "${RES_DIR}" "${ROOT}/results"
[ -n "${DUMP}" ] && mkdir -p "${DUMP}"
cd "${ROOT}"

export HF_HOME=${HF_HOME:-/content/hf}
export PYTHONUNBUFFERED=1
export RAY_memory_monitor_refresh_ms=0
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
export TORCHELASTIC_USE_AGENT_STORE=False
export USE_LIBUV=0

# 显存自适应：支持 80GB (A100-80G) / 40GB (A100-40G) / 24GB (L4) 三档自动调节
VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' || echo 80000)
if [ "${VRAM_MIB:-80000}" -lt 30000 ]; then
  GPU_MEM=${GPU_MEM:-0.22}
  FSDP_STRATEGY=${FSDP_STRATEGY:-fsdp2}
  ACTOR_MODEL_DTYPE=${ACTOR_MODEL_DTYPE:-bfloat16}
  REF_MODEL_DTYPE=${REF_MODEL_DTYPE:-bfloat16}
  OFFLOAD_POLICY=${OFFLOAD_POLICY:-true}
  REF_OFFLOAD=${REF_OFFLOAD:-true}
  ACTOR_OFFLOAD=${ACTOR_OFFLOAD:-true}
  PPO_MAX_TOKEN_LEN=${PPO_MAX_TOKEN_LEN:-8192}
  echo "[自适应] 显存 ${VRAM_MIB} MiB (<30GB, 如 L4 24G)：启用 FSDP2 + model_dtype=bf16 + offload_policy, GPU_MEM=${GPU_MEM}"
elif [ "${VRAM_MIB:-80000}" -lt 60000 ]; then
  GPU_MEM=${GPU_MEM:-0.25}
  FSDP_STRATEGY=${FSDP_STRATEGY:-fsdp2}
  ACTOR_MODEL_DTYPE=${ACTOR_MODEL_DTYPE:-bfloat16}
  REF_MODEL_DTYPE=${REF_MODEL_DTYPE:-bfloat16}
  OFFLOAD_POLICY=${OFFLOAD_POLICY:-false}
  REF_OFFLOAD=${REF_OFFLOAD:-true}
  ACTOR_OFFLOAD=${ACTOR_OFFLOAD:-false}
  PPO_MAX_TOKEN_LEN=${PPO_MAX_TOKEN_LEN:-16384}
  echo "[自适应] 显存 ${VRAM_MIB} MiB (<60GB, 如 A100 40G)：启用 FSDP2 + model_dtype=bf16 + GPU_MEM=${GPU_MEM}"
else
  # ≥60GB（G4 95G / A100-80G）：显存充足，FSDP2 + bf16 更省且更快；
  # 原来默认 fsdp + fp32 会吃掉 ~68GB，导致 vLLM 只剩 26GB 初始化失败（2026-11-24 实测）。
  GPU_MEM=${GPU_MEM:-0.6}
  FSDP_STRATEGY=${FSDP_STRATEGY:-fsdp2}
  ACTOR_MODEL_DTYPE=${ACTOR_MODEL_DTYPE:-bfloat16}
  REF_MODEL_DTYPE=${REF_MODEL_DTYPE:-bfloat16}
  OFFLOAD_POLICY=${OFFLOAD_POLICY:-false}
  REF_OFFLOAD=${REF_OFFLOAD:-false}
  ACTOR_OFFLOAD=${ACTOR_OFFLOAD:-false}
  PPO_MAX_TOKEN_LEN=${PPO_MAX_TOKEN_LEN:-16384}
fi
GRAD_CKPT=${GRAD_CKPT:-true}

echo "== 环境 (${RUN}) =="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
free -g | head -2 || true
echo "STEPS=${STEPS} TRAIN_BS=${TRAIN_BS} GPU_MEM=${GPU_MEM} REF_OFFLOAD=${REF_OFFLOAD} SAVE_FREQ=${SAVE_FREQ} TOOL_REWARD_WEIGHT=${TOOL_REWARD_WEIGHT} SELECTIVE_REWARD_WEIGHT=${SELECTIVE_REWARD_WEIGHT} SELECTIVE_PENALTY_RATIO=${SELECTIVE_PENALTY_RATIO}"
echo "OUT_DIR=${OUT_DIR} LOG=${LOG}"

# 新开会话续跑：如果本地还没有 checkpoint，而 Drive 里有上次存下的最新 step，先拉回本地供 resume_mode=auto 使用
if [ "${RESUME_FROM_DRIVE}" = "1" ] && [ ! -f "${OUT_DIR}/latest_checkpointed_iteration.txt" ] && \
   [ -f "${DRIVE}/checkpoints/${RUN}/latest_checkpointed_iteration.txt" ]; then
  LAST_DRV_STEP=$(tr -d '[:space:]' < "${DRIVE}/checkpoints/${RUN}/latest_checkpointed_iteration.txt")
  if [ -n "${LAST_DRV_STEP}" ] && [ -d "${DRIVE}/checkpoints/${RUN}/global_step_${LAST_DRV_STEP}" ]; then
    echo "== 从 Drive 恢复断点 global_step_${LAST_DRV_STEP} 到 ${OUT_DIR} =="
    mkdir -p "${OUT_DIR}"
    rsync -a --timeout=900 "${DRIVE}/checkpoints/${RUN}/global_step_${LAST_DRV_STEP}" "${OUT_DIR}/"
    cp -f "${DRIVE}/checkpoints/${RUN}/latest_checkpointed_iteration.txt" "${OUT_DIR}/"
    echo "断点恢复完成：将从 step ${LAST_DRV_STEP} 续跑"
  fi
fi

# 检查是否已有正在运行的训练进程（应对网页闪断重连后再次点击 Cell）
if [ -f "${PID_FILE}" ] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
  TRAIN_PID=$(cat "${PID_FILE}")
  echo "== 检测到后台训练已在运行 (PID=${TRAIN_PID})，直接附着看门狗监控 =="
else
  rm -f "${RC_FILE}"
  if command -v setsid >/dev/null 2>&1; then
    DETACH=setsid
  else
    DETACH=nohup
  fi
  echo "== 启动后台训练进程 (${DETACH} 脱离 WebSocket) =="
  "${DETACH}" bash -c '
    set -o pipefail
    STEPS="'"${STEPS}"'" SEED="'"${SEED}"'" TRAIN_BS="'"${TRAIN_BS}"'" MINI_BS="'"${MINI_BS}"'" \
    NGPU=1 TP=1 ROLLOUT_GPU_MEM="'"${GPU_MEM}"'" \
    GRAD_CKPT="'"${GRAD_CKPT}"'" FSDP_STRATEGY="'"${FSDP_STRATEGY}"'" OFFLOAD_POLICY="'"${OFFLOAD_POLICY}"'" \
    ACTOR_MODEL_DTYPE="'"${ACTOR_MODEL_DTYPE}"'" REF_MODEL_DTYPE="'"${REF_MODEL_DTYPE}"'" \
    REF_OFFLOAD="'"${REF_OFFLOAD}"'" ACTOR_OFFLOAD="'"${ACTOR_OFFLOAD}"'" \
    PPO_MAX_TOKEN_LEN="'"${PPO_MAX_TOKEN_LEN}"'" \
    OUT_DIR="'"${OUT_DIR}"'" MAX_RESPONSE="'"${MAX_RESPONSE}"'" SAVE_FREQ="'"${SAVE_FREQ}"'" \
    TOOL_REWARD_WEIGHT="'"${TOOL_REWARD_WEIGHT}"'" \
    SELECTIVE_REWARD_WEIGHT="'"${SELECTIVE_REWARD_WEIGHT}"'" \
    SELECTIVE_PENALTY_RATIO="'"${SELECTIVE_PENALTY_RATIO}"'" \
    CALL_COST="'"${CALL_COST}"'" \
    TRAIN_FILES="'"${TRAIN_FILES}"'" \
    DUMP_DIR="'"${DUMP}"'" MASK_DEBUG="'"${MASK_DEBUG:-0}"'" \
      bash "'"${TRAIN_SCRIPT}"'" > "'"${LOG}"'" 2>&1 < /dev/null
    echo $? > "'"${RC_FILE}"'"
  ' < /dev/null > /dev/null 2>&1 &
  TRAIN_PID=$!
  echo "${TRAIN_PID}" > "${PID_FILE}"
  echo "后台 PID=${TRAIN_PID} 已启动，日志写入 ${LOG}"
fi

LAST_SYNCED_STEP=""
if [ -f "${DRIVE}/checkpoints/${RUN}/latest_checkpointed_iteration.txt" ]; then
  LAST_SYNCED_STEP=$(tr -d '[:space:]' < "${DRIVE}/checkpoints/${RUN}/latest_checkpointed_iteration.txt" || true)
fi

sync_to_drive() {
  [ "${CKPT_SYNC}" = "1" ] && [ -d "${DRIVE}" ] || return 0
  mkdir -p "${DRIVE}/checkpoints/${RUN}" "${DRIVE}/logs" "${DRIVE}/results"
  rsync -a --timeout=120 "${LOG_DIR}/" "${DRIVE}/logs/" 2>/dev/null || true
  rsync -a --exclude="hf_*" --timeout=120 "${RES_DIR}/" "${DRIVE}/results/" 2>/dev/null || true

  if [ -f "${OUT_DIR}/latest_checkpointed_iteration.txt" ]; then
    local cur_step
    cur_step=$(tr -d '[:space:]' < "${OUT_DIR}/latest_checkpointed_iteration.txt" || true)
    if [ -n "${cur_step}" ] && [ "${cur_step}" != "${LAST_SYNCED_STEP}" ] && \
       [ -d "${OUT_DIR}/global_step_${cur_step}" ]; then
      echo "  -> [$(date '+%H:%M:%S')] 检测到新 checkpoint global_step_${cur_step}，正在同步到 Drive..."
      if rsync -a --delete --timeout=900 "${OUT_DIR}/global_step_${cur_step}" "${DRIVE}/checkpoints/${RUN}/" 2>/dev/null; then
        cp -f "${OUT_DIR}/latest_checkpointed_iteration.txt" "${DRIVE}/checkpoints/${RUN}/" 2>/dev/null || true
        # 清理 Drive 上旧的 step 分片，只保留最新 1 个（每个 21GB，防占满 Drive）
        for old_dir in "${DRIVE}/checkpoints/${RUN}"/global_step_*; do
          [ -d "${old_dir}" ] || continue
          [ "$(basename "${old_dir}")" = "global_step_${cur_step}" ] || rm -rf "${old_dir}" 2>/dev/null || true
        done
        LAST_SYNCED_STEP="${cur_step}"
        echo "  -> [$(date '+%H:%M:%S')] global_step_${cur_step} 已同步到 Drive"
      else
        echo "  -> [$(date '+%H:%M:%S')] 警告：global_step_${cur_step} 同步超时，下轮重试"
      fi
    fi
  fi
}

START_TS=$(date +%s)
echo "== 进入看门狗监控（每 ${HEARTBEAT_SEC}s 打印一次心跳；中断本 Cell 不会杀死后台训练）=="
while kill -0 "${TRAIN_PID}" 2>/dev/null; do
  sleep "${HEARTBEAT_SEC}" || true
  kill -0 "${TRAIN_PID}" 2>/dev/null || break

  NOW_TS=$(date +%s)
  ELAPSED_M=$(( (NOW_TS - START_TS) / 60 ))
  GPU_STAT=$(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null | head -1 || echo "n/a")
  RAM_STAT=$(free -g 2>/dev/null | awk '/^Mem:/ {print $3"/"$2"GB"}' || echo "n/a")
  PROGRESS=$((grep -E "step:[0-9]+|global_step|\[mask-debug\]" "${LOG}" 2>/dev/null || true) | tail -1 | cut -c1-110)
  [ -n "${PROGRESS}" ] || PROGRESS=$((tail -n 1 "${LOG}" 2>/dev/null || true) | cut -c1-110)
  [ -n "${PROGRESS}" ] || PROGRESS="初始化中..."

  echo "[$(date '+%H:%M:%S')] 存活 (${ELAPSED_M}m, PID=${TRAIN_PID}) | GPU: ${GPU_STAT} | RAM: ${RAM_STAT} | ${PROGRESS}"
  sync_to_drive
done

# 等几秒确保 setsid 子 shell 已写出 RC_FILE
for _ in 1 2 3; do
  [ -f "${RC_FILE}" ] && break
  sleep 1
done
RC=$(cat "${RC_FILE}" 2>/dev/null || echo 1)
rm -f "${PID_FILE}"

sync_to_drive

if [ "${RC}" -ne 0 ]; then
  echo "!! 训练异常退出 (exit=${RC})，${LOG} 最后 60 行："
  tail -n 60 "${LOG}" 2>/dev/null || true
  exit "${RC}"
fi

echo "== 训练正常结束 (exit=0) =="
tail -n 15 "${LOG}" 2>/dev/null || true
ls -d "${OUT_DIR}"/global_step_* 2>/dev/null | sort -V | tail -3 || echo "!! 没有生成 checkpoint"

if [ "${AUTO_FINISH}" = "1" ] && ls -d "${OUT_DIR}"/global_step_* >/dev/null 2>&1; then
  echo "== 自动合并最新 checkpoint 为 HF 格式并备份到 Drive =="
  RUN="${RUN}" CKPT_DIR="${OUT_DIR}" bash "${ROOT}/scripts/colab/finish_colab.sh"
fi
