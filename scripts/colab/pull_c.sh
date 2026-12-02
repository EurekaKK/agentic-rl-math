#!/usr/bin/env bash
# C 的单趟巡检（给 Orca automation 每 10 分钟调一次）：看 → 拉 → 评 → 删。**不等待**。
#
#   bash scripts/colab/pull_c.sh
#
# 设计要点
# - 每一趟都必须能在几分钟内跑完（automation 的唤醒有超时），所以评测是**远端 detached
#   启动 + 下一趟检查**，而不是在这一趟里等 15 分钟。
# - 幂等：本地已有完整 jsonl 就跳过；远端已有 HF 权重就不再合并。
# - 不依赖任何长驻后台进程——这是 2026-12-02 那次「训练跑完了但 8 小时没人取」的直接教训。
set -uo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
RT="python3 ${REPO}/scripts/colab/runtime.py"
RUN=${RUN:-grpo_tool_c}
STEPS=${STEPS:-20}
OUT="${REPO}/results/${RUN}"
RT_FILE="${OUT}/runtime.txt"
PROGRESS="${OUT}/PROGRESS.md"
LOG="${OUT}/pull.log"
mkdir -p "${OUT}/logs" "${OUT}/hf"

say() { printf '== [%s] %s\n' "$(date '+%m-%d %H:%M:%S')" "$*" | tee -a "${LOG}"; }
logline() { printf -- '- %s | %s\n' "$(date '+%m-%d %H:%M')" "$*" >> "${PROGRESS}"; }

RUNTIME=$(cat "${RT_FILE}" 2>/dev/null || true)
[ -n "${RUNTIME}" ] || { say "没有 runtime.txt（还没抢到卡）"; logline "等待抢卡"; exit 0; }

if ! $RT list 2>/dev/null | grep -q "${RUNTIME}"; then
  say "实例已不存在（${RUNTIME}）"
  logline "实例已回收；本地已有：$(ls "${OUT}/hf" 2>/dev/null | tr '\n' ' ')"
  exit 0
fi

# --- 1. 拉远端已经合并好的 HF 权重 ----------------------------------------
HF_ROOT=/content/results/hf_${RUN}
HF_DIRS=$($RT run "${RUNTIME}" "ls -d ${HF_ROOT}/global_step_* 2>/dev/null" 2>/dev/null | tr -d '\r')
for dir in ${HF_DIRS}; do
  step=$(basename "${dir}" | sed 's/global_step_//')
  local_dir="${OUT}/hf/global_step_${step}"
  [ -f "${local_dir}/model.safetensors" ] && continue
  say "拉回 global_step_${step}（3.2 GB，约 6 分钟）"
  mkdir -p "${local_dir}"
  for f in config.json generation_config.json tokenizer.json tokenizer_config.json \
           vocab.json merges.txt chat_template.jinja model.safetensors; do
    $RT run "${RUNTIME}" "test -f ${dir}/${f} && echo Y" 2>/dev/null | grep -q Y || continue
    $RT download "${RUNTIME}" "content/results/hf_${RUN}/global_step_${step}/${f}" "${local_dir}/${f}" >/dev/null 2>&1 \
      || say "  !! ${f} 拉取失败"
  done
  [ -f "${local_dir}/model.safetensors" ] && logline "已拉回 global_step_${step}"
done

# --- 2. 训练还没完 → 只报进度 --------------------------------------------
DONE=$($RT run "${RUNTIME}" "test -f /content/logs/chain_${RUN}.done && echo YES" 2>/dev/null | tr -d '[:space:]')
if [ "${DONE}" != "YES" ]; then
  STATUS=$($RT run "${RUNTIME}" "tr '\r' '\n' < /content/logs/train_${RUN}.log 2>/dev/null | grep -oE '[0-9]+/${STEPS} \[' | tail -1" 2>/dev/null | tr -d '[:space:]')
  CKPT=$($RT run "${RUNTIME}" "cat /content/checkpoints/${RUN}/latest_checkpointed_iteration.txt 2>/dev/null" 2>/dev/null | tr -d '[:space:]')
  say "训练中：${STATUS:-未知} ckpt=${CKPT:-无}"
  logline "训练中 ${STATUS:-?} ckpt=${CKPT:-无}"
  exit 0
fi

# --- 3. 训练完成 → 评测（远端 detached 起，下一趟收）---------------------
DATA=/content/agentic_rl/data
MODEL=${HF_ROOT}/global_step_${STEPS}
eval_cell() { # $1=名字 $2=data $3=dataset $4=期望条数
  local name=$1 file=$2 ds=$3 expect=$4
  local local_out="${OUT}/${name}.jsonl"
  if [ -f "${local_out}" ] && [ "$(grep -c . "${local_out}")" = "${expect}" ]; then
    return 0
  fi
  local remote_n
  remote_n=$($RT run "${RUNTIME}" "grep -c . /content/results/${name}.jsonl 2>/dev/null" 2>/dev/null | tr -d '[:space:]')
  if [ "${remote_n}" = "${expect}" ] && $RT run "${RUNTIME}" "grep -q 'acc=' /content/logs/${name}.log && echo D" 2>/dev/null | grep -q D; then
    $RT download "${RUNTIME}" "content/results/${name}.jsonl" "${local_out}" >/dev/null 2>&1 \
      && logline "已拉回 ${name}（${expect} 条）"
    return 0
  fi
  if $RT run "${RUNTIME}" "pgrep -f '[e]val_react.py.*${name}' >/dev/null && echo RUNNING" 2>/dev/null | grep -q RUNNING; then
    say "${name} 仍在跑（远端）"
    return 1
  fi
  say "启动评测 ${name}"
  $RT run "${RUNTIME}" "cd /content/agentic_rl && setsid nohup env PATH=/content/venv/bin:\$PATH PYTHONUNBUFFERED=1 PYTHONPATH=/content/agentic_rl/src HF_HOME=/content/hf VLLM_WORKER_MULTIPROC_METHOD=spawn /content/venv/bin/python scripts/eval_react.py --data ${file} --dataset ${ds} --model ${MODEL} --max-turns 4 --max-tokens 2048 --max-model-len 8192 --prompt-variant default --gpu-memory-utilization 0.85 --out /content/results/${name}.jsonl > /content/logs/${name}.log 2>&1 < /dev/null & echo launched" >/dev/null
  logline "已启动 ${name} 评测"
  return 1
}

ALL_DONE=1
eval_cell musttool_default "${DATA}/datasets/musttool.jsonl" gsm8k 200 || ALL_DONE=0
eval_cell gsm8k_full "${DATA}/processed/gsm8k_test.parquet" gsm8k 1319 || ALL_DONE=0

if [ "${ALL_DONE}" = "0" ]; then
  say "评测进行中，下一趟继续"
  exit 0
fi

# --- 4. 三格齐 → 汇总、通知、删实例 --------------------------------------
"${REPO}/.venv/bin/python" "${REPO}/scripts/colab/summarize_runs.py" --run-dir "${OUT}" --final-step "${STEPS}" >>"${LOG}" 2>&1 || true
logline "全部完成（SUMMARY.md 已生成），删除实例"
say "删除实例 ${RUNTIME}"
$RT delete "${RUNTIME}" >/dev/null 2>&1 || true
osascript -e "display notification \"C 完成：${STEPS} 步，两格评测已回传，实例已释放\" with title \"pi · C\" sound name \"Glass\"" 2>/dev/null || true
say "结束"
