#!/usr/bin/env bash
# 训练监控：定期把日志拉回本地，并在每个 checkpoint 落盘后合并成 HF 权重再拉走。
#
#   bash scripts/colab/monitor_train.sh <runtime> <run 名> [轮询秒数]
#
# 为什么必须这么干：Colab 的 runtime 会被回收（实测 T4 约 1 小时就没了），
# API 创建的 runtime 又没有 Drive 可写，所以「只在最后取一次结果」等于赌它不挂。
# 这里每 3 分钟拉一次日志，每个 checkpoint 合并 + 下载（3.3 GB，约 2 分钟）。
set -uo pipefail

RUNTIME=${1:?用法: monitor_train.sh <runtime> <run> [间隔秒]}
RUN=${2:?}
INTERVAL=${3:-180}

REPO=$(cd "$(dirname "$0")/../.." && pwd)
RT="python3 ${REPO}/scripts/colab/runtime.py"
OUT=${OUT:-${REPO}/results/${RUN}}
LOGDIR=${LOGDIR:-/content/logs}
CKPTDIR=${CKPTDIR:-/content/checkpoints/${RUN}}
HFDIR=${HFDIR:-/content/results/hf_${RUN}}
mkdir -p "${OUT}/logs" "${OUT}/hf"

say() { echo "== [$(date '+%H:%M:%S')] $* =="; }
run() { $RT run "${RUNTIME}" "$1" 2>/dev/null; }

say "监控 ${RUN} @ ${RUNTIME}，每 ${INTERVAL}s 一次"
LAST_STEP=""
LAST_MERGED=""

while true; do
  # 会话被回收时 run 会报 Requested entity was not found；直接退出，别空转
  if ! run "test -d ${CKPTDIR} && echo ALIVE" | grep -q ALIVE; then
    say "!! runtime 不可用或还在启动（${CKPTDIR} 不存在）"
    sleep "${INTERVAL}"
    continue
  fi

  # 1. 日志
  $RT download "${RUNTIME}" "${LOGDIR}/train_${RUN}.log" "${OUT}/logs/train_${RUN}.log" >/dev/null 2>&1 || true

  # 2. 最新 checkpoint
  STEP=$(run "cat ${CKPTDIR}/latest_checkpointed_iteration.txt 2>/dev/null" | tr -d '[:space:]')
  if [ -n "${STEP}" ] && [ "${STEP}" != "${LAST_STEP}" ]; then
    say "检测到 global_step_${STEP}"
    LAST_STEP=${STEP}
  fi

  # 3. 合并 + 下载（每个 checkpoint 只做一次）
  if [ -n "${LAST_STEP}" ] && [ "${LAST_STEP}" != "${LAST_MERGED}" ]; then
    if run "test -f ${HFDIR}/global_step_${LAST_STEP}/config.json && echo MERGED" | grep -q MERGED; then
      say "global_step_${LAST_STEP} 已合并"
    else
      say "合并 global_step_${LAST_STEP}（约 1–2 分钟）"
      run "cd /content/agentic_rl && setsid nohup env PYTHONPATH=/content/agentic_rl/src /content/venv/bin/python -m verl.model_merger merge --backend fsdp --local_dir ${CKPTDIR}/global_step_${LAST_STEP}/actor --target_dir ${HFDIR}/global_step_${LAST_STEP} > /content/logs/merge_${LAST_STEP}.log 2>&1 < /dev/null & echo merging"
      for _ in $(seq 1 30); do
        sleep 20
        if run "test -f ${HFDIR}/global_step_${LAST_STEP}/config.json && echo MERGED" | grep -q MERGED; then
          say "合并完成"
          break
        fi
      done
    fi
    if run "test -f ${HFDIR}/global_step_${LAST_STEP}/config.json && echo MERGED" | grep -q MERGED; then
      for f in config.json generation_config.json tokenizer.json tokenizer_config.json \
               vocab.json merges.txt chat_template.jinja model.safetensors; do
        local_dst="${OUT}/hf/global_step_${LAST_STEP}/${f}"
        [ -f "${local_dst}" ] && continue
        mkdir -p "$(dirname "${local_dst}")"
        $RT download "${RUNTIME}" "content/results/hf_${RUN}/global_step_${LAST_STEP}/${f}" "${local_dst}" >/dev/null 2>&1 \
          && say "  拉回 ${f}" || say "  !! ${f} 拉取失败"
      done
      LAST_MERGED=${LAST_STEP}
    fi
  fi

  # 4. 训练是否结束
  RC=$(run "cat ${LOGDIR}/train_${RUN}.rc 2>/dev/null" | tr -d '[:space:]')
  if [ -n "${RC}" ]; then
    say "训练结束，退出码 ${RC}"
    $RT download "${RUNTIME}" "${LOGDIR}/train_${RUN}.log" "${OUT}/logs/train_${RUN}.log" >/dev/null 2>&1 || true
    break
  fi

  TAIL=$(run "tail -n 1 ${LOGDIR}/train_${RUN}.log 2>/dev/null | cut -c1-120" || true)
  say "step=${LAST_STEP:-?} | ${TAIL}"
  sleep "${INTERVAL}"
done
say "监控退出。日志在 ${OUT}/logs，合并权重在 ${OUT}/hf"
