#!/usr/bin/env bash
# S3 全流程：抢卡 → 装环境 → 全参 SFT → 三格评测 → 拉回结果。
#
#   bash scripts/colab/run_s3_pipeline.sh
#
# 抢卡顺序：L4（最便宜且够用）→ A100 → G4。T4 不能用：全参 SFT 的 AdamW 状态要 ~20 GB，
# 15 GB 显存放不下（LoRA 可以，全参不行）。
#
# 评测口径与主实验一致：G4/A100 bf16（L4 上 fp16）、`max_tokens=2048`、`max_model_len=8192`、
# 默认 ReAct prompt、4 轮上限。跨精度不能直接相减，汇总里会标注实际 dtype。
set -uo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
RT="python3 ${REPO}/scripts/colab/runtime.py"
LAUNCH="python3 ${REPO}/scripts/colab/launch_detached.py"
OUT="${REPO}/results/s3_teacher"
RUN_NAME=${RUN_NAME:-sft_tool_teacher}
ROUNDS=${ROUNDS:-30}
SPECS=${SPECS:-"L4/STANDARD A100/STANDARD G4/STANDARD"}
mkdir -p "${OUT}/logs"

say() { printf '== [%s] %s\n' "$(date '+%m-%d %H:%M:%S')" "$*"; }
run() { $RT run "${RUNTIME}" "$1"; }

curl -s -o /dev/null -m 15 https://oauth2.googleapis.com/token || { echo "!! Google 不通"; exit 1; }

# ---------------------------------------------------------------------------
# 1. 抢卡（复用已有的，避免重复开）
# ---------------------------------------------------------------------------
RUNTIME=$($RT list 2>/dev/null | awk 'NF{print $1; exit}')
if [ -n "${RUNTIME}" ]; then
  say "复用 ${RUNTIME}"
else
  for round in $(seq 1 "${ROUNDS}"); do
    for spec in ${SPECS}; do
      out=$($RT create "${spec}" 2>&1 | tail -1)
      say "r${round} ${spec} → ${out:0:60}"
      case "${out}" in
        *成功*) RUNTIME=$($RT list | awk 'NF{print $1; exit}'); break 2 ;;
      esac
      sleep 12
    done
    sleep 30
  done
fi
[ -n "${RUNTIME}" ] || { echo "!! 没抢到卡"; exit 1; }
say "使用 ${RUNTIME}"
echo "${RUNTIME}" > "${OUT}/runtime.txt"

# ---------------------------------------------------------------------------
# 2. SFT（run_s3_teacher.sh 自带装环境、传数据、拉回权重）
# ---------------------------------------------------------------------------
say "进入 SFT 阶段"
RUNTIME="${RUNTIME}" SFT_WAIT_ONLY="${SFT_WAIT_ONLY:-0}" bash "${REPO}/scripts/colab/run_s3_teacher.sh" 2>&1 | tee -a "${OUT}/logs/sft.log"
WEIGHTS="${OUT}/hf_sft"
[ -f "${WEIGHTS}/model.safetensors" ] || { echo "!! SFT 权重没拉回来，停止"; exit 1; }
say "SFT 权重已拉回：$(du -sh "${WEIGHTS}" | cut -f1)"

# --- 闸门：本地冒烟「会不会调工具」（2 分钟，不用 GPU）---------------------
# 2026-11-30 那次训完 242 步、loss 0.26，跑完 40 分钟评测才发现工具调用率 0.00。
# 这里先看生成的头几个 token 里有没有 <tool_call>，不通过就不浪费 GPU 时间。
say "本地冒烟：检查 SFT 权重会不会发 <tool_call>"
if ! "${REPO}/.venv/bin/python" "${REPO}/scripts/check_sft_emission.py" --model "${WEIGHTS}"; then
  echo "!! 冒烟不通过：模型不发 <tool_call>，跳过评测（省 40 分钟 GPU）"
  osascript -e 'display notification "S3 SFT 冒烟不通过：模型不会调工具，已跳过评测" with title "pi · S3" sound name "Basso"' 2>/dev/null || true
  exit 1
fi
say "冒烟通过，继续评测"

# ---------------------------------------------------------------------------
# 3. 权重传回远端做评测（本地拉回是为了防回收，评测还得在卡上跑）
# ---------------------------------------------------------------------------
REMOTE_MODEL=/content/models/${RUN_NAME}
# 训练产物还在远端时直接在上面评测，省一次 3.3 GB 上传
if run "test -f /content/checkpoints/sft_tool_teacher/model.safetensors && echo HAVE" | grep -q HAVE; then
  REMOTE_MODEL=/content/checkpoints/sft_tool_teacher
  say "远端已有训练产物，直接在 ${REMOTE_MODEL} 评测"
elif ! run "test -f ${REMOTE_MODEL}/model.safetensors && echo HAVE" | grep -q HAVE; then
  say "把权重传回远端 ${REMOTE_MODEL}"
  run "mkdir -p ${REMOTE_MODEL}"
  for f in config.json generation_config.json tokenizer.json tokenizer_config.json \
           vocab.json merges.txt chat_template.jinja model.safetensors; do
    [ -f "${WEIGHTS}/${f}" ] || continue
    $RT upload "${RUNTIME}" "${WEIGHTS}/${f}" "${REMOTE_MODEL#/}/${f}"
  done
fi
run "test -f ${REMOTE_MODEL}/model.safetensors && du -sh ${REMOTE_MODEL}"

# ---------------------------------------------------------------------------
# 4. 三格评测（每格跑完立即拉回；完成判据是「行数对得上 + 日志有 acc=」）
# ---------------------------------------------------------------------------
DATA=/content/agentic_rl/data
eval_cell() { # $1=名字 $2=data 文件 $3=dataset $4=期望条数
  local name=$1 file=$2 ds=$3 expect=$4
  local local_out="${OUT}/${name}.jsonl"
  local have
  have=$( [ -f "${local_out}" ] && grep -c . "${local_out}" || echo 0 )
  if [ "${have}" = "${expect}" ]; then
    say "跳过 ${name}（本地已有 ${have} 条）"
    return 0
  fi
  say "评测 ${name}（期望 ${expect} 条）"
  run "cd /content/agentic_rl && setsid nohup env PATH=/content/venv/bin:\$PATH PYTHONUNBUFFERED=1 PYTHONPATH=/content/agentic_rl/src HF_HOME=/content/hf VLLM_WORKER_MULTIPROC_METHOD=spawn /content/venv/bin/python scripts/eval_react.py --data ${file} --dataset ${ds} --model ${REMOTE_MODEL} --max-turns 4 --max-tokens 2048 --max-model-len 8192 --prompt-variant default --gpu-memory-utilization 0.85 --out /content/results/${name}.jsonl > /content/logs/${name}.log 2>&1 < /dev/null & echo launched"
  for _ in $(seq 1 80); do
    sleep 30
    local n
    n=$(run "grep -c . /content/results/${name}.jsonl 2>/dev/null" | tr -d '[:space:]')
    if [ "${n}" = "${expect}" ] && # eval_react.py 的汇总行是 `react agent (...) acc=0.xxx`，行首没有 acc=，
# 写成 `grep -q '^acc='` 会永远匹配不到、每格白等 40 分钟（2026-11-30 踩）
    run "grep -q 'acc=' /content/logs/${name}.log && echo D" | grep -q D; then
      say "${name} 完成（${n} 条）"
      break
    fi
    run "tail -n 1 /content/logs/${name}.log 2>/dev/null | cut -c1-90"
  done
  $RT download "${RUNTIME}" "content/results/${name}.jsonl" "${local_out}" >/dev/null 2>&1 \
    && say "拉回 ${name}（$(grep -c . "${local_out}" 2>/dev/null || echo 0) 条）" \
    || say "!! ${name} 拉取失败"
  $RT download "${RUNTIME}" "content/logs/${name}.log" "${OUT}/logs/${name}.log" >/dev/null 2>&1 || true
}

eval_cell musttool_default "${DATA}/datasets/musttool.jsonl" gsm8k 200
eval_cell gsm8k_full      "${DATA}/processed/gsm8k_test.parquet" gsm8k 1319
eval_cell math500         "${DATA}/datasets/math500_test.jsonl" math 500

# ---------------------------------------------------------------------------
# 5. 汇总 + 通知
# ---------------------------------------------------------------------------
"${REPO}/.venv/bin/python" "${REPO}/scripts/colab/summarize_runs.py" --run-dir "${OUT}" --final-step sft \
  >> "${OUT}/logs/summary.log" 2>&1 && say "汇总写入 ${OUT}/SUMMARY*.md" || say "!! 汇总失败"

TOTAL=$(cat "${OUT}"/*.jsonl 2>/dev/null | wc -l | tr -d ' ')
osascript -e "display notification \"S3 SFT 完成：三格评测共 ${TOTAL} 条，结果在 results/s3_teacher\" with title \"pi · S3\" sound name \"Glass\"" 2>/dev/null || true
say "全流程结束"
