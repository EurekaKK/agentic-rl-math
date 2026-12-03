#!/usr/bin/env bash
# E-cost 实验的分阶段推进脚本：**一次调用只推进一步**，给 Orca automation 每 10 分钟跑一趟。
#
#   bash scripts/colab/ecost_stage.sh          # 推进一步（看 STAGE 文件决定做哪步）
#   bash scripts/colab/ecost_stage.sh --status # 只打印状态
#
# 为什么分阶段：automation 每次唤醒是一个新进程、有时间上限；把「抢卡 → 装环境 → 拉权重 →
# 开训 → 拉 checkpoint → 评测 → 收尾」拆成独立步骤，任一步超时或被杀都不会前功尽弃。
# 每一步都幂等：重跑只会重做没做完的部分。
set -uo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
RT="python3 ${REPO}/scripts/colab/runtime.py"
RUN=${RUN:-grpo_tool_ecost}
STEPS=${STEPS:-20}
CALL_COST=${CALL_COST:-0.3}
OUT="${REPO}/results/${RUN}"
STATE="${OUT}/stage"
RT_FILE="${OUT}/runtime.txt"
PROGRESS="${OUT}/PROGRESS.md"
LOG="${OUT}/pass.log"
MANIFEST="${REPO}/results/day42/e8_manifest.json"
INIT_LOCAL="${REPO}/results/grpo_tool_e8c/hf/global_step_100"
mkdir -p "${OUT}/logs" "${OUT}/hf"

say() { printf '== [%s] %s\n' "$(date '+%m-%d %H:%M:%S')" "$*" | tee -a "${LOG}"; }
logline() { printf -- '- %s | %s\n' "$(date '+%m-%d %H:%M')" "$*" >> "${PROGRESS}"; }
stage() { cat "${STATE}" 2>/dev/null || echo 0; }
setstage() { echo "$1" > "${STATE}"; }
RUNTIME=$(cat "${RT_FILE}" 2>/dev/null || true)

if [ "${1:-}" = "--status" ]; then
  echo "stage=$(stage) runtime=${RUNTIME:-无}"
  tail -3 "${PROGRESS}" 2>/dev/null
  exit 0
fi

# 已完成就不再动
if [ -f "${OUT}/SUMMARY.md" ]; then
  echo "已完成（SUMMARY.md 存在）"
  exit 0
fi

# ---------- stage 0：抢卡 -------------------------------------------------
if [ "$(stage)" = "0" ]; then
  say "stage0 抢卡（最多 3 轮）"
  OUT_RT=$($RT list 2>/dev/null | awk 'NF{print $1; exit}')
  for round in 1 2 3; do
    [ -n "${OUT_RT}" ] && break
    for spec in L4/STANDARD A100/STANDARD G4/STANDARD; do
      out=$($RT create "${spec}" 2>&1 | tail -1)
      say "  r${round} ${spec} → ${out:0:46}"
      case "${out}" in *成功*) OUT_RT=$($RT list | awk 'NF{print $1; exit}'); break 2;; esac
      sleep 6
    done
    sleep 15
  done
  if [ -n "${OUT_RT}" ]; then
    echo "${OUT_RT}" > "${RT_FILE}"
    say "抢到 ${OUT_RT}"
    logline "抢到 ${OUT_RT}"
    setstage 1
  else
    logline "抢卡失败（继续等下一趟）"
  fi
  exit 0
fi

# 之后所有阶段都需要 runtime 存在
if ! $RT list 2>/dev/null | grep -q "${RUNTIME}"; then
  say "实例 ${RUNTIME} 已不存在"
  logline "实例已回收；本地已有 $(ls "${OUT}/hf" 2>/dev/null | tr '\n' ' ')"
  cp "${STATE}" "${STATE}.lost" 2>/dev/null || true
  echo 0 > "${STATE}"      # 回到抢卡（除非已出结果）
  exit 0
fi

# ---------- stage 1：代码 + 环境 -----------------------------------------
if [ "$(stage)" = "1" ]; then
  say "stage1 装环境"
  bash "${REPO}/scripts/colab/make_bundle.sh" >/dev/null
  $RT upload "${RUNTIME}" "${REPO}/results/colab/agentic_rl.tgz" content/agentic_rl.tgz >/dev/null
  $RT run "${RUNTIME}" "tar -xzf /content/agentic_rl.tgz -C /content 2>/dev/null; echo ok" >/dev/null
  if ! $RT run "${RUNTIME}" "test -x /content/venv/bin/python && test -f /content/models/Qwen3-1.7B/config.json && echo READY" 2>/dev/null | grep -q READY; then
    $RT run "${RUNTIME}" "mkdir -p /content/logs && setsid nohup bash /content/agentic_rl/scripts/colab/setup_colab.sh > /content/logs/setup_detached.log 2>&1 < /dev/null & echo started" >/dev/null
    logline "环境安装中"
    exit 0    # 下一趟再检查
  fi
  say "环境就绪"
  setstage 2
  exit 0
fi

# ---------- stage 2：从 Drive 拉 E8 权重 ---------------------------------
if [ "$(stage)" = "2" ]; then
  if ! $RT run "${RUNTIME}" "test -f /content/models/e8_init/model.safetensors && echo HAVE" 2>/dev/null | grep -q HAVE; then
    say "stage2 从 Drive 拉 E8 权重"
    $RT run "${RUNTIME}" "/content/venv/bin/python -c 'import gdown' 2>/dev/null || uv pip install --python /content/venv/bin/python -q gdown" >/dev/null
    $RT upload "${RUNTIME}" "${REPO}/scripts/colab/fetch_drive.py" content/fetch_drive.py >/dev/null
    $RT upload "${RUNTIME}" "${MANIFEST}" content/e8_manifest.json >/dev/null
    $RT run "${RUNTIME}" "mkdir -p /content/models/e8_init && /content/venv/bin/python /content/fetch_drive.py --manifest /content/e8_manifest.json /content/models/e8_init" 2>&1 | tail -3 | tee -a "${LOG}"
  fi
  LOCAL=$(wc -c < "${INIT_LOCAL}/model.safetensors" | tr -d ' ')
  REMOTE=$($RT run "${RUNTIME}" "wc -c < /content/models/e8_init/model.safetensors 2>/dev/null" 2>/dev/null | tr -d '[:space:]')
  if [ "${REMOTE}" = "${LOCAL}" ]; then
    say "权重校验通过（${LOCAL} bytes）"
    setstage 3
  else
    logline "权重未就绪（remote=${REMOTE:-0}）"
  fi
  exit 0
fi

# ---------- stage 3：混合数据 + 开训 -------------------------------------
if [ "$(stage)" = "3" ]; then
  say "stage3 建数据并开训（CALL_COST=${CALL_COST}）"
  $RT run "${RUNTIME}" "cd /content/agentic_rl && /content/venv/bin/python scripts/build_mix_data.py --gsm data/processed/gsm8k_train_tool.parquet --math data/processed/math_train_tool.parquet --musttool data/datasets/musttool.jsonl --musttool-repeat 32 --out data/processed/mix_train_tool.parquet 2>&1 | tail -1" >/dev/null
  CHAIN="bash scripts/colab/train_colab.sh > /content/logs/launcher_${RUN}.log 2>&1; PYTHONPATH=/content/agentic_rl/src /content/venv/bin/python -m verl.model_merger merge --backend fsdp --local_dir /content/checkpoints/${RUN}/global_step_${STEPS}/actor --target_dir /content/results/hf_${RUN}/global_step_${STEPS} > /content/logs/merge_chain_${RUN}.log 2>&1; echo done > /content/logs/chain_${RUN}.done"
  $RT run "${RUNTIME}" "cd /content/agentic_rl && setsid nohup env MODEL=/content/models/e8_init STEPS=${STEPS} TRAIN_BS=32 MINI_BS=16 SAVE_FREQ=5 SELECTIVE_REWARD_WEIGHT=1.0 SELECTIVE_PENALTY_RATIO=1.0 CALL_COST=${CALL_COST} TOOL_REWARD_WEIGHT=0.0 REWARD_DEBUG=1 TRAIN_FILES=/content/agentic_rl/data/processed/mix_train_tool.parquet RUN=${RUN} CKPT_SYNC=0 AUTO_FINISH=0 bash -c '${CHAIN}' > /dev/null 2>&1 < /dev/null & echo launched" >/dev/null
  sleep 60
  DBG=$($RT run "${RUNTIME}" "cat /tmp/reward_debug.txt 2>/dev/null | head -1" 2>/dev/null)
  say "reward_debug: ${DBG:-无}"
  logline "已开训（CALL_COST=${CALL_COST}）；reward_debug=${DBG:-无}"
  setstage 4
  exit 0
fi

# ---------- stage 4：训练中，拉已合并的 checkpoint ------------------------
HF_ROOT=/content/results/hf_${RUN}
if [ "$(stage)" = "4" ]; then
  HF_DIRS=$($RT run "${RUNTIME}" "ls -d ${HF_ROOT}/global_step_* 2>/dev/null" 2>/dev/null | tr -d '\r')
  for dir in ${HF_DIRS}; do
    step=$(basename "${dir}" | sed 's/global_step_//')
    local_dir="${OUT}/hf/global_step_${step}"
    [ -f "${local_dir}/model.safetensors" ] && continue
    say "拉回 global_step_${step}"
    mkdir -p "${local_dir}"
    for f in config.json generation_config.json tokenizer.json tokenizer_config.json \
             vocab.json merges.txt chat_template.jinja model.safetensors; do
      $RT run "${RUNTIME}" "test -f ${dir}/${f} && echo Y" 2>/dev/null | grep -q Y || continue
      $RT download "${RUNTIME}" "content/results/hf_${RUN}/global_step_${step}/${f}" "${local_dir}/${f}" >/dev/null 2>&1 || say "  !! ${f}"
    done
    [ -f "${local_dir}/model.safetensors" ] && logline "已保留权重 global_step_${step}"
  done

  DONE=$($RT run "${RUNTIME}" "test -f /content/logs/chain_${RUN}.done && echo YES" 2>/dev/null | tr -d '[:space:]')
  if [ "${DONE}" = "YES" ]; then
    say "训练完成（远端已合并）"
    logline "训练完成"
    setstage 5
  else
    STATUS=$($RT run "${RUNTIME}" "tr '\r' '\n' < /content/logs/train_${RUN}.log 2>/dev/null | grep -oE '[0-9]+/${STEPS} \[' | tail -1" 2>/dev/null | tr -d '[:space:]')
    say "训练中 ${STATUS:-?}"
    logline "训练中 ${STATUS:-?}"
  fi
  exit 0
fi

# ---------- stage 5：评测（远端 detached，下一趟收）---------------------
DATA=/content/agentic_rl/data
MODEL=${HF_ROOT}/global_step_${STEPS}
if [ "$(stage)" = "5" ]; then
  ALL=1
  for spec in "musttool_default:${DATA}/datasets/musttool.jsonl:gsm8k:200" \
              "gsm8k_full:${DATA}/processed/gsm8k_test.parquet:gsm8k:1319"; do
    name=${spec%%:*}; rest=${spec#*:}; file=${rest%%:*}; rest=${rest#*:}; ds=${rest%%:*}; expect=${rest##*:}
    local_out="${OUT}/${name}.jsonl"
    if [ -f "${local_out}" ] && [ "$(grep -c . "${local_out}")" = "${expect}" ]; then continue; fi
    remote_n=$($RT run "${RUNTIME}" "grep -c . /content/results/${name}.jsonl 2>/dev/null" 2>/dev/null | tr -d '[:space:]')
    if [ "${remote_n}" = "${expect}" ] && $RT run "${RUNTIME}" "grep -q 'acc=' /content/logs/${name}.log && echo D" 2>/dev/null | grep -q D; then
      $RT download "${RUNTIME}" "content/results/${name}.jsonl" "${local_out}" >/dev/null 2>&1 \
        && { say "拉回 ${name}"; logline "已拉回 ${name}"; }
      continue
    fi
    if $RT run "${RUNTIME}" "pgrep -f '[e]val_react.py.*${name}' >/dev/null && echo R" 2>/dev/null | grep -q R; then
      say "${name} 远端在跑"; ALL=0; continue
    fi
    say "启动评测 ${name}"
    $RT run "${RUNTIME}" "cd /content/agentic_rl && setsid nohup env PATH=/content/venv/bin:\$PATH PYTHONUNBUFFERED=1 PYTHONPATH=/content/agentic_rl/src HF_HOME=/content/hf VLLM_WORKER_MULTIPROC_METHOD=spawn /content/venv/bin/python scripts/eval_react.py --data ${file} --dataset ${ds} --model ${MODEL} --max-turns 4 --max-tokens 2048 --max-model-len 8192 --prompt-variant default --gpu-memory-utilization 0.85 --out /content/results/${name}.jsonl > /content/logs/${name}.log 2>&1 < /dev/null & echo launched" >/dev/null
    logline "已启动 ${name}"
    ALL=0
  done
  [ "${ALL}" = "1" ] && { setstage 6; say "评测完成"; }
  exit 0
fi

# ---------- stage 6：收尾（汇总 + 删实例）--------------------------------
if [ "$(stage)" = "6" ]; then
  say "stage6 收尾"
  "${REPO}/.venv/bin/python" "${REPO}/scripts/colab/summarize_runs.py" --run-dir "${OUT}" --final-step "${STEPS}" >>"${LOG}" 2>&1 || true
  # 权重双保险：本地已有 final ckpt 才删实例
  if [ -f "${OUT}/hf/global_step_${STEPS}/model.safetensors" ] || \
     { mkdir -p "${OUT}/hf/global_step_${STEPS}"; for f in config.json model.safetensors tokenizer.json; do
         $RT download "${RUNTIME}" "content/results/hf_${RUN}/global_step_${STEPS}/${f}" "${OUT}/hf/global_step_${STEPS}/${f}" >/dev/null 2>&1; done; }; then
    logline "收尾完成，删除实例"
    say "删除实例 ${RUNTIME}"
    $RT delete "${RUNTIME}" >/dev/null 2>&1 || true
    osascript -e "display notification \"E-cost 完成：${STEPS} 步，结果与权重已回传，实例已释放\" with title \"pi · E-cost\" sound name \"Glass\"" 2>/dev/null || true
    setstage 7
  else
    say "!! 本地权重不完整，先不删实例"
  fi
  exit 0
fi

echo "stage=$(stage)（7=已完成）"
