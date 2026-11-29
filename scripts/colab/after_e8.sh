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
# 只接受纯数字：runtime 抖动时会回一句 JSON（{"session":...}），
# 直接拿去拼路径就会去合并 global_step_{"session"...}（2026-11-29 踩过）。
echo "${CUR}" | grep -qxE '[0-9]+' || CUR=""
echo "${ALIVE}" | grep -qxE '[0-9]+' || ALIVE=0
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

# 有没有这只 eval 还活着。用 >/dev/null + echo YES，不依赖 pgrep -c 的输出格式（macOS/Linux 差异）。
eval_running() { run "pgrep -f '[e]val_react.py.*$1' >/dev/null && echo YES" | grep -q YES; }

eval_cell() { # $1=名字 $2=data 文件 $3=dataset $4=额外参数 $5=期望条数
  local name=$1 file=$2 ds=$3 extra=$4 expect=$5
  local local_out="${OUT}/${name}.jsonl"
  local rlog="/content/logs/${name}.log"
  local have
  have=$( [ -f "${local_out}" ] && grep -c . "${local_out}" || echo 0 )
  # 条数必须对得上：eval_react.py 是边跑边写 jsonl 的，中途拉回来的半截文件
  # 会被当成「这一格已完成」（2026-11-29：MATH-500 拉到 24/500 条就出汇总了）。
  if [ "${have}" = "${expect}" ]; then
    say "跳过 ${name}（本地已有 ${have} 条）"
    return 0
  fi
  local remote_n
  remote_n=$(run "grep -c . /content/results/${name}.jsonl 2>/dev/null" | tr -d '[:space:]')
  if [ "${remote_n}" = "${expect}" ] && run "grep -q 'acc=' ${rlog} && echo DONE" | grep -q DONE; then
    say "远端已有 ${name}（${remote_n} 条，acc 已打印），直接拉回"
  else
    if eval_running "${name}"; then
      say "${name} 已在跑，改为等着它"
    elif [ -n "${remote_n}" ] && [ "${remote_n}" -gt 0 ] 2>/dev/null; then
      # 半截文件：重跑会覆盖，但先记一笔，免得以为是完整结果
      say "${name} 远端只有 ${remote_n}/${expect} 条（上一轮被打断），重跑"
      run "rm -f /content/results/${name}.jsonl" >/dev/null 2>&1 || true
    fi
    if ! eval_running "${name}"; then
      say "评测 ${name}"
      # PATH 必须带 /content/venv/bin：flashinfer 的采样 kernel 走 JIT，要调 venv 里的 ninja
      # （2026-11-29 巡检发现：缺 ninja 时 vLLM 引擎直接 Engine core initialization failed，白等 1 小时）
      run "cd /content/agentic_rl && setsid nohup env PATH=/content/venv/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin PYTHONUNBUFFERED=1 PYTHONPATH=/content/agentic_rl/src HF_HOME=/content/hf VLLM_WORKER_MULTIPROC_METHOD=spawn /content/venv/bin/python scripts/eval_react.py --data ${file} --dataset ${ds} --model ${MODEL} --max-turns 4 --max-tokens 2048 --max-model-len 8192 --prompt-variant default --gpu-memory-utilization 0.85 --out /content/results/${name}.jsonl ${extra} > ${rlog} 2>&1 < /dev/null & echo launched"
    fi
    for _ in $(seq 1 120); do
      sleep 30
      # 引擎起不来 / 进程死了就当场放弃，别空等 60 分钟（上一版就在这白等）
      if run "grep -qE 'Engine core initialization failed|CUDA out of memory' ${rlog} && echo BAD" | grep -q BAD; then
        say "!! ${name} 引擎初始化失败，见 ${rlog}"
        return 1
      fi
      # [e] 写法避免 pgrep 匹配到执行这条命令的 shell 自己（它会出现在自己的 cmdline 里）
      if ! run "pgrep -f '[e]val_react.py.*${name}' >/dev/null || grep -q 'acc=' ${rlog} && echo LIVE" | grep -q LIVE; then
        say "!! ${name} 评测进程已退出但没有 acc=，见 ${rlog}"
        return 1
      fi
      run "grep -q 'acc=' ${rlog} && echo DONE" | grep -q DONE && break
      run "tail -n 1 ${rlog} | cut -c1-90"
    done
  fi
  $RT download "${RUNTIME}" "content/results/${name}.jsonl" "${local_out}" >>"${LOG}" 2>&1 || true
  $RT download "${RUNTIME}" "content/logs/${name}.log" "${OUT}/logs/${name}.log" >>"${LOG}" 2>&1 || true
  have=$( [ -f "${local_out}" ] && grep -c . "${local_out}" || echo 0 )
  if [ "${have}" = "${expect}" ]; then
    say "拉回 ${name}（${have} 条）"
    return 0
  fi
  say "!! ${name} 只有 ${have}/${expect} 条，不算完成"
  return 1
}

FAILED=""
for cell in "musttool_default|${DATA}/datasets/musttool.jsonl|gsm8k|" \
            "gsm8k_full|${DATA}/processed/gsm8k_test.parquet|gsm8k|" \
            "math500|${DATA}/datasets/math500_test.jsonl|math|"; do
  IFS='|' read -r c_name c_file c_ds c_extra <<< "${cell}"
  case "${c_name}" in
    musttool_default) c_expect=200 ;;
    gsm8k_full) c_expect=1319 ;;
    math500) c_expect=500 ;;
    *) c_expect=0 ;;
  esac
  eval_cell "${c_name}" "${c_file}" "${c_ds}" "${c_extra}" "${c_expect}" || FAILED="${FAILED} ${c_name}"
done
if [ -n "${FAILED}" ]; then
  say "!! 以下格失败，等 watchdog 重试：${FAILED}"
  exit 1
fi

# --- 4. 汇总 ---------------------------------------------------------------
"${REPO}/.venv/bin/python" "${REPO}/scripts/colab/summarize_runs.py" \
  --run-dir "${OUT}" --final-step "${FINAL}" >>"${LOG}" 2>&1 \
  && say "汇总写入 ${OUT}/SUMMARY.md" || say "!! 汇总失败"

say "全部完成"
