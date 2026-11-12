#!/usr/bin/env bash
# Day 31：带工具 GRPO 的冒烟（2×4090）。只验证链路，不启动正式训练。
#
#   bash /root/agentic_rl/scripts/cloud/day31.sh
#
# 做完四件事：生成工具版 parquet → 跑 2 步（MASK_DEBUG + DUMP）→ 检查 [mask-debug]
# → 用 inspect_tool_rollout.py 打印轨迹。任何一项不对就以非 0 退出，别急着开正式训练。
set -euo pipefail

ROOT=${ROOT:-/root}
VENV=${VENV:-${ROOT}/venv}
REPO=${REPO:-${ROOT}/agentic_rl}
MODEL=${MODEL:-${ROOT}/data/models/Qwen3-1.7B}
DATA_DIR=${DATA_DIR:-${ROOT}/data/processed}
LOGDIR=${ROOT}/logs
RES=${RES:-${ROOT}/results}
DUMP=${DUMP:-${RES}/rollout_dumps}
SMOKE_STEPS=${SMOKE_STEPS:-2}
SMOKE_OUT=${SMOKE_OUT:-${ROOT}/checkpoints/grpo_tool_smoke}
LOG=${LOGDIR}/tool_smoke.log

mkdir -p "${LOGDIR}" "${RES}" "${DUMP}"
cd "${REPO}"
export PATH="${VENV}/bin:${PATH}"
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export PYTHONUNBUFFERED=1
export PYTHON=${VENV}/bin/python

echo "== 机器 =="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
free -g | head -2
df -h / | tail -1
GPU_COUNT=$(nvidia-smi -L | wc -l | tr -d ' ')
if [ "${GPU_COUNT}" -gt 2 ]; then GPU_COUNT=2; fi
NGPU=${NGPU:-${GPU_COUNT}}
TP=${TP:-${NGPU}}
MEM_GB=$(free -g | awk '/^Mem:/{print $2}')
if [ "${MEM_GB}" -lt 30 ]; then
  echo "!! 内存只有 ${MEM_GB}GB：verl 的 actor + ref + vLLM 会 OOM，换 16 核 / 48GB 的实例"
  exit 1
fi
echo "用 ${NGPU} 卡、TP=${TP}"

echo "== 数据 =="
for f in gsm8k_train.parquet math_train.parquet; do
  [ -f "${DATA_DIR}/${f}" ] || { echo "!! 缺 ${DATA_DIR}/${f}，先跑 scripts/cloud/setup.sh"; exit 1; }
done
"${PYTHON}" scripts/build_tool_data.py --dataset all --out-dir "${DATA_DIR}"

echo "== 冒烟 ${SMOKE_STEPS} 步（NGPU=${NGPU:-2} TP=${TP:-2}）=="
rm -rf "${SMOKE_OUT}"
set +e
STEPS="${SMOKE_STEPS}" \
  NGPU=${NGPU} TP=${TP} ROLLOUT_GPU_MEM=${ROLLOUT_GPU_MEM:-0.4} \
  OUT_DIR="${SMOKE_OUT}" MASK_DEBUG=1 DUMP_DIR="${DUMP}" \
  bash configs/grpo_tool_qwen3_1_7b.sh > "${LOG}" 2>&1
STATUS=$?
set -e
if [ ${STATUS} -ne 0 ]; then
  echo "!! 冒烟失败（exit ${STATUS}），最后 40 行："
  tail -40 "${LOG}"
  grep -m3 -E "ModuleNotFoundError|ImportError|out of memory|MemoryError|Killed" "${LOG}" || true
  exit ${STATUS}
fi

echo "== 检查 mask =="
REPORTS=$(grep -c "\[mask-debug\]" "${LOG}" || true)
echo "mask-debug 报告 ${REPORTS:-0} 条"
if ! grep -q "\[mask-debug\]" "${LOG}"; then
  echo "!! 没有 mask-debug 输出：MASK_DEBUG 没生效（检查 AGENT_LOOP / PYTHONPATH）"
  exit 1
fi
if grep -q "!!!" "${LOG}"; then
  echo "!! mask 有问题："
  grep "!!!" "${LOG}"
  exit 1
fi
grep -q "ok: 工具观察段 mask=0" "${LOG}" || { echo "!! 没看到 mask 校验通过的标记"; exit 1; }

echo "== 看轨迹 =="
"${PYTHON}" scripts/inspect_tool_rollout.py "${DUMP}" --show 2 | tee "${RES}/tool_smoke_traces.txt"

WITH_TOOL=$(grep -oE "samples with >=1 call: [0-9]+" "${RES}/tool_smoke_traces.txt" | tail -1 | grep -oE "[0-9]+$" || echo 0)
if [ "${WITH_TOOL}" = "0" ]; then
  echo "!! 一条工具调用都没有：先查工具版 parquet 的 tools_kwargs / hermes 解析器"
  exit 1
fi

echo
echo "冒烟通过。日志 ${LOG}，轨迹 ${RES}/tool_smoke_traces.txt"
echo "下一步（二选一）："
echo "  bash scripts/cloud/baseline1.sh                     # 重跑 baseline 1 全量，约 50 分钟"
echo "  STEPS=300 bash configs/grpo_tool_qwen3_1_7b.sh      # 正式训练（tmux 里跑）"
