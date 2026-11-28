#!/usr/bin/env bash
# E8 无人值守收尾：等训练结束 → 合并最后一个 checkpoint → 跑三格评测 → 写汇总。
#
#   RUNTIME=runtimes/xxx bash scripts/colab/after_e8.sh
#
# 由 watchdog_e8.sh 周期拉起（Orca automation 每 10 分钟），所以每一步都必须可重入：
# 已经做完的事检测到就跳过，绝不重复跑 40 分钟的评测。
set -uo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
RT="python3 ${REPO}/scripts/colab/runtime.py"
RUNTIME=${RUNTIME:?需要 RUNTIME=runtimes/xxx}
RUN=${RUN:-grpo_tool_e8c}
STEPS=${STEPS:-100}
OUT="${REPO}/results/${RUN}"
HF_REMOTE="/content/results/hf_${RUN}"
LOG="${OUT}/after_e8.log"
mkdir -p "${OUT}" "${OUT}/logs" "${OUT}/hf"

say() { printf '== [%s] %s\n' "$(date '+%m-%d %H:%M:%S')" "$*" | tee -a "${LOG}"; }
run() { $RT run "${RUNTIME}" "$1" 2>/dev/null; }

# 互斥锁：macOS 没有 flock，用 mkdir 的原子性。watchdog 被重复唤醒时会起两个实例，
# 训练结束那一刻两个实例会同时抓同一张卡跑评测（2026-11-29 由 pi-agent 巡检发现）。
LOCK="${OUT}/.after_e8.lock"
if ! mkdir "${LOCK}" 2>/dev/null; then
  HOLDER_AGE=$(( $(date +%s) - $(stat -f %m "${LOCK}" 2>/dev/null || echo 0) ))
  if [ "${HOLDER_AGE}" -gt 3600 ]; then
    say "清理 ${HOLDER_AGE}s 前的僵尸锁"
    rm -rf "${LOCK}" && mkdir "${LOCK}" 2>/dev/null || { say "拿不到锁，退出"; exit 0; }
  else
    say "另一个实例正在跑（锁 ${HOLDER_AGE}s），退出"
    exit 0
  fi
fi
trap 'rm -rf "${LOCK}"' EXIT

say "开始（RUN=${RUN}，目标 ${STEPS} 步）"

# --- 1. 训练是否结束 -------------------------------------------------------
CUR=$(run "cat /content/checkpoints/${RUN}/latest_checkpointed_iteration.txt 2>/dev/null" | tr -d '[:space:]')
ALIVE=$(run "ps aux | grep -c '[m]ain_ppo'" | tr -d '[:space:]')
if echo "${CUR}" | grep -qx "${STEPS}"; then
  say "训练已完成（ckpt=${CUR}）"
elif [ "${ALIVE:-0}" = "0" ]; then
  say "训练进程已不在，ckpt=${CUR:-无}；按当前最新 ckpt 收尾"
else
  say "训练仍在跑：ckpt=${CUR:-无}，进程存活 ${ALIVE}"
  exit 0   # 交给 watchdog 下次再叫
fi

# --- 2. 合并最后一个 checkpoint（幂等） ------------------------------------
FINAL=${CUR:-${STEPS}}
if ! run "test -f ${HF_REMOTE}/global_step_${FINAL}/model.safetensors && echo M" | grep -q M; then
  say "合并 global_step_${FINAL}"
  run "cd /content/agentic_rl && setsid nohup env PYTHONPATH=/content/agentic_rl/src /content/venv/bin/python -m verl.model_merger merge --backend fsdp --local_dir /content/checkpoints/${RUN}/global_step_${FINAL}/actor --target_dir ${HF_REMOTE}/global_step_${FINAL} > /content/logs/merge_final.log 2>&1 < /dev/null & echo merging"
  for _ in $(seq 1 30); do
    sleep 20
    run "test -f ${HF_REMOTE}/global_step_${FINAL}/model.safetensors && echo M" | grep -q M && break
  done
fi
if ! run "test -f ${HF_REMOTE}/global_step_${FINAL}/model.safetensors && echo M" | grep -q M; then
  say "!! 合并失败，看 /content/logs/merge_final.log"
  exit 1
fi
say "权重就绪 ${HF_REMOTE}/global_step_${FINAL}"

# --- 3. 三格评测（每格跑完立即拉回，幂等：已有明细就跳过） ----------------
DATA=/content/agentic_rl/data
MODEL=${HF_REMOTE}/global_step_${FINAL}

eval_cell() { # $1=名字 $2=data 文件 $3=dataset $4=额外参数
  local name=$1 file=$2 ds=$3 extra=$4
  local local_out="${OUT}/${name}.jsonl"
  if [ -s "${local_out}" ]; then
    say "跳过 ${name}（本地已有 $(wc -l < "${local_out}" | tr -d ' ') 条）"
    return 0
  fi
  if run "test -f /content/results/${name}.jsonl && grep -c . /content/results/${name}.jsonl" | grep -qE '^[0-9]+'; then
    say "远端已有 ${name}，直接拉回"
  else
    say "评测 ${name}"
    run "cd /content/agentic_rl && setsid nohup env PYTHONUNBUFFERED=1 PYTHONPATH=/content/agentic_rl/src HF_HOME=/content/hf VLLM_WORKER_MULTIPROC_METHOD=spawn /content/venv/bin/python scripts/eval_react.py --data ${file} --dataset ${ds} --model ${MODEL} --max-turns 4 --max-tokens 2048 --max-model-len 8192 --prompt-variant default --gpu-memory-utilization 0.85 --out /content/results/${name}.jsonl ${extra} > /content/logs/${name}.log 2>&1 < /dev/null & echo launched"
    for _ in $(seq 1 120); do
      sleep 30
      run "test -f /content/results/${name}.jsonl && echo F" | grep -q F || continue
      # 评测脚本收尾时会打印 acc=，用它当完成信号
      run "grep -q '^acc=' /content/logs/${name}.log && echo DONE" | grep -q DONE && break
      run "tail -n 1 /content/logs/${name}.log | cut -c1-90"
    done
  fi
  $RT download "${RUNTIME}" "content/results/${name}.jsonl" "${local_out}" >>"${LOG}" 2>&1 \
    && say "拉回 ${name}（$(wc -l < "${local_out}" | tr -d ' ') 条）" \
    || say "!! ${name} 拉取失败"
  $RT download "${RUNTIME}" "content/logs/${name}.log" "${OUT}/logs/${name}.log" >>"${LOG}" 2>&1 || true
}

eval_cell musttool_default "${DATA}/datasets/musttool.jsonl" gsm8k ""
eval_cell gsm8k_full       "${DATA}/processed/gsm8k_test.parquet" gsm8k ""
eval_cell math500          "${DATA}/datasets/math500_test.jsonl" math ""

# --- 4. 汇总 ---------------------------------------------------------------
"${REPO}/.venv/bin/python" "${REPO}/scripts/colab/summarize_runs.py" \
  --run-dir "${OUT}" --final-step "${FINAL}" >>"${LOG}" 2>&1 \
  && say "汇总写入 ${OUT}/SUMMARY.md" || say "!! 汇总失败"

say "全部完成"
