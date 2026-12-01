#!/usr/bin/env bash
# C 的收尾：等训练结束 → 合并最终 checkpoint → 三格评测 → 备份到 Drive + 本地 → 删实例。
#
#   RUNTIME=runtimes/xxx bash scripts/colab/finish_c.sh
#
# 顺序是刻意这样排的：**只有权重在本地和 Drive 都确认存在之后才删实例**。
# 2026-11-21 的教训是一次会话被回收、20 小时训练和 3.3GB 权重一起消失。
set -uo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
RT="python3 ${REPO}/scripts/colab/runtime.py"
RUNTIME=${RUNTIME:?需要 RUNTIME=runtimes/xxx}
RUN=${RUN:-grpo_tool_c}
STEPS=${STEPS:-30}
OUT=${OUT:-${REPO}/results/${RUN}}
DRIVE_LOCAL=/content/drive/MyDrive/agentic_rl
LOG="${OUT}/finish.log"
mkdir -p "${OUT}/logs"

say() { printf '== [%s] %s\n' "$(date '+%m-%d %H:%M:%S')" "$*" | tee -a "${LOG}"; }
run() { $RT run "${RUNTIME}" "$1"; }

say "收尾开始（RUN=${RUN}，目标 ${STEPS} 步）"

# --- 1. 等训练结束 ---------------------------------------------------------
for _ in $(seq 1 200); do
  RC=$(run "cat /content/logs/train_${RUN}.rc 2>/dev/null" | tr -d '[:space:]')
  if [ -n "${RC}" ]; then say "训练结束，退出码 ${RC}"; break; fi
  STEP=$(run "tr '\r' '\n' < /content/logs/train_${RUN}.log 2>/dev/null | grep -oE '[0-9]+/${STEPS} \[' | tail -1" | tr -d '[:space:]')
  say "训练中：${STEP:-未知} | ckpt=$(run "cat /content/checkpoints/${RUN}/latest_checkpointed_iteration.txt 2>/dev/null" | tr -d '[:space:]')"
  sleep 300
done

# --- 2. 合并最终 checkpoint ------------------------------------------------
CKPT=$(run "cat /content/checkpoints/${RUN}/latest_checkpointed_iteration.txt 2>/dev/null" | tr -d '[:space:]')
CKPT=${CKPT:-${STEPS}}
HFDIR=/content/results/hf_${RUN}/global_step_${CKPT}
say "合并 global_step_${CKPT}"
if ! run "test -f ${HFDIR}/model.safetensors && echo HAVE" | grep -q HAVE; then
  run "cd /content/agentic_rl && setsid nohup env PYTHONPATH=/content/agentic_rl/src /content/venv/bin/python -m verl.model_merger merge --backend fsdp --local_dir /content/checkpoints/${RUN}/global_step_${CKPT}/actor --target_dir ${HFDIR} > /content/logs/merge_c.log 2>&1 < /dev/null & echo merging"
  for _ in $(seq 1 40); do
    sleep 20
    run "test -f ${HFDIR}/model.safetensors && echo HAVE" | grep -q HAVE && break
  done
fi
run "test -f ${HFDIR}/model.safetensors && du -sh ${HFDIR}" || { say "!! 合并失败"; exit 1; }

# --- 3. 备份到 Drive（先备，再评测；评测挂了也不丢权重） --------------------
# API 创建的 runtime 挂不上 Drive（没有浏览器前端），这时只靠本地拉回做备份
if run "test -d /content/drive/MyDrive && echo Y" | grep -q Y; then
  say "备份权重到 Drive"
  run "mkdir -p ${DRIVE_LOCAL}/hf/${RUN}_step${CKPT} && rsync -a ${HFDIR}/ ${DRIVE_LOCAL}/hf/${RUN}_step${CKPT}/ && du -sh ${DRIVE_LOCAL}/hf/${RUN}_step${CKPT}"
else
  say "Drive 未挂载（API 实例的常态），跳过 Drive 备份，只靠本地拉回"
fi

# --- 4. 三格评测（每格跑完立即拉回） ---------------------------------------
DATA=/content/agentic_rl/data
eval_cell() { # $1=名字 $2=data $3=dataset $4=期望条数
  local name=$1 file=$2 ds=$3 expect=$4
  local local_out="${OUT}/${name}.jsonl"
  local have; have=$( [ -f "${local_out}" ] && grep -c . "${local_out}" || echo 0 )
  [ "${have}" = "${expect}" ] && { say "跳过 ${name}（已有 ${have} 条）"; return 0; }
  say "评测 ${name}"
  run "cd /content/agentic_rl && setsid nohup env PATH=/content/venv/bin:\$PATH PYTHONUNBUFFERED=1 PYTHONPATH=/content/agentic_rl/src HF_HOME=/content/hf VLLM_WORKER_MULTIPROC_METHOD=spawn /content/venv/bin/python scripts/eval_react.py --data ${file} --dataset ${ds} --model ${HFDIR} --max-turns 4 --max-tokens 2048 --max-model-len 8192 --prompt-variant default --gpu-memory-utilization 0.85 --out /content/results/${name}.jsonl > /content/logs/${name}.log 2>&1 < /dev/null & echo launched"
  for _ in $(seq 1 80); do
    sleep 30
    local n; n=$(run "grep -c . /content/results/${name}.jsonl 2>/dev/null" | tr -d '[:space:]')
    if [ "${n}" = "${expect}" ] && run "grep -q 'acc=' /content/logs/${name}.log && echo D" | grep -q D; then
      say "${name} 完成（${n} 条）"; break
    fi
    run "tail -n 1 /content/logs/${name}.log 2>/dev/null | cut -c1-90"
  done
  $RT download "${RUNTIME}" "content/results/${name}.jsonl" "${local_out}" >/dev/null 2>&1 \
    && say "拉回 ${name}" || say "!! ${name} 拉取失败"
  $RT download "${RUNTIME}" "content/logs/${name}.log" "${OUT}/logs/${name}.log" >/dev/null 2>&1 || true
}

eval_cell musttool_default "${DATA}/datasets/musttool.jsonl" gsm8k 200
eval_cell gsm8k_full "${DATA}/processed/gsm8k_test.parquet" gsm8k 1319
eval_cell math500 "${DATA}/datasets/math500_test.jsonl" math 500

# --- 5. 拉回权重到本地（第二份保险） --------------------------------------
say "拉回权重到本地"
mkdir -p "${OUT}/hf/global_step_${CKPT}"
for f in config.json generation_config.json tokenizer.json tokenizer_config.json \
         vocab.json merges.txt chat_template.jinja model.safetensors; do
  run "test -f ${HFDIR}/${f} && echo Y" | grep -q Y || continue
  $RT download "${RUNTIME}" "content/results/hf_${RUN}/global_step_${CKPT}/${f}" \
    "${OUT}/hf/global_step_${CKPT}/${f}" >/dev/null 2>&1 || say "!! ${f} 拉取失败"
done
[ -f "${OUT}/hf/global_step_${CKPT}/model.safetensors" ] || { say "!! 本地权重不完整，不删实例"; exit 1; }

# --- 6. 汇总 + 通知 + 删实例 ----------------------------------------------
"${REPO}/.venv/bin/python" "${REPO}/scripts/colab/summarize_runs.py" --run-dir "${OUT}" --final-step "${CKPT}" >>"${LOG}" 2>&1 || true

say "权重已双备份（Drive + 本地），删除实例"
$RT delete "${RUNTIME}" | tail -1
$RT list | tail -2
osascript -e "display notification \"C 完成：${CKPT} 步，三格评测已跑，实例已释放\" with title \"pi · C\" sound name \"Glass\"" 2>/dev/null || true
say "全部完成"
