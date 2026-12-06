#!/usr/bin/env bash
# 阶段 3.8 收官实验一键链（总计 ~3 小时 / ¥9，跑完即正式封板）：
#   1) [并行后台] 从 ModelScope 拉 Qwen/Qwen3-4B（不占 GPU，0 额外时间成本）
#   2) [Stage 1, ~2.3h] cot_first 原生工具 GRPO + 极轻成本 δ=0.05（50 步，W=0.0，从 base 起步）
#   3) [Stage 2, ~10m]  S3-teacher --fp32-master 60 步探针（验证 bf16 ULP 舍入假说）
#   4) [Stage 3, ~20m]  Qwen3-4B MATH-500 eval-only 2 格（纯 CoT vs cot_first 挂工具）
#
# 用法（AutoDL 48G，放 tmux 里跑）：
#   tmux new -d -s finale "ROOT=/root/autodl-tmp bash /root/autodl-tmp/agentic_rl/scripts/cloud/run_finale.sh"
set -uo pipefail

ROOT=${ROOT:-/root/autodl-tmp}
REPO=${REPO:-${ROOT}/agentic_rl}
V=${V:-${ROOT}/venv}
DATA=${DATA:-${ROOT}/data/processed}
LOG=${ROOT}/logs/finale_master.log
SKIP_RL=${SKIP_RL:-0}
SKIP_SFT=${SKIP_SFT:-0}
SKIP_4B=${SKIP_4B:-0}

export PATH="${V}/bin:/usr/local/cuda/bin:${PATH}"
export PYTHON="${V}/bin/python"
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HOME=${HF_HOME:-${ROOT}/hf}
export USE_HUB_KERNELS=${USE_HUB_KERNELS:-0}
export VERL_DIST_BACKEND=${VERL_DIST_BACKEND:-gloo}
export PYTHONUNBUFFERED=1

mkdir -p "${ROOT}/logs" "${ROOT}/results" "${ROOT}/data/models"
say() { echo "== [$(date '+%F %T')] $*" | tee -a "${LOG}"; }

# 0) 并行后台下载 Qwen3-4B（ModelScope 直拉，不占 GPU）
if [ "${SKIP_4B}" = "0" ] && [ ! -f "${ROOT}/data/models/Qwen3-4B/config.json" ]; then
  say "启动后台下载 Qwen/Qwen3-4B (ModelScope)"
  cat > "${ROOT}/logs/dl_qwen4b.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/autodl-tmp
DST=${ROOT}/data/models/Qwen3-4B
mkdir -p "${DST}"
${ROOT}/venv/bin/python -c '
import urllib.request, json
url = "https://www.modelscope.cn/api/v1/models/Qwen/Qwen3-4B/repo/files?Revision=master"
data = json.loads(urllib.request.urlopen(url, timeout=20).read())
files = [f["Path"] for f in data["Data"]["Files"] if f["Type"] == "blob"]
open("/root/autodl-tmp/logs/qwen4b_files.txt", "w").write("\n".join(files) + "\n")
'
BASE="https://www.modelscope.cn/models/Qwen/Qwen3-4B/resolve/master"
while read -r f; do
  [ -z "$f" ] && continue
  mkdir -p "$(dirname "${DST}/${f}")"
  [ -s "${DST}/${f}" ] || curl -fSL --retry 3 "${BASE}/${f}" -o "${DST}/${f}"
done < "${ROOT}/logs/qwen4b_files.txt"
${ROOT}/venv/bin/python -c 'from transformers import AutoConfig, AutoTokenizer; AutoConfig.from_pretrained("/root/autodl-tmp/data/models/Qwen3-4B"); AutoTokenizer.from_pretrained("/root/autodl-tmp/data/models/Qwen3-4B"); print("QWEN3_4B_READY")'
echo "DONE $(date)" > "${ROOT}/logs/DL_4B_DONE"
EOF
  chmod +x "${ROOT}/logs/dl_qwen4b.sh"
  rm -f "${ROOT}/logs/DL_4B_DONE"
  nohup bash "${ROOT}/logs/dl_qwen4b.sh" > "${ROOT}/logs/dl_qwen4b.log" 2>&1 &
fi

# 1) Stage 1: cot_first + CALL_COST=0.05 (50 steps from Qwen3-1.7B)
if [ "${SKIP_RL}" = "0" ]; then
  say "STAGE 1/3: 启动 grpo_tool_cotfirst_d005 (cot_first, δ=0.05, W=0.0, 50步)"
  USE_HUB_KERNELS="${USE_HUB_KERNELS}" VERL_DIST_BACKEND="${VERL_DIST_BACKEND}" \
    ROOT="${ROOT}" RUN=grpo_tool_cotfirst_d005 \
    INIT="${ROOT}/data/models/Qwen3-1.7B" \
    STEPS=50 CALL_COST=0.05 W=0.0 TEMPERATURE=1.0 TOP_P=1.0 ENTROPY_COEFF=0.001 \
    PROMPT_VARIANT=cot_first EVAL_MATH=1 \
    bash "${REPO}/scripts/cloud/auto_ecost.sh" >> "${LOG}" 2>&1 \
    && say "STAGE 1/3 完成: grpo_tool_cotfirst_d005" \
    || say "!! STAGE 1/3 失败，继续后续探针"
fi

# 2) Stage 2: S3-teacher --fp32-master 60 步探针（~10 分钟）
SFT_PARQUET="${DATA}/sft/sft_tool_coldstart_train.parquet"
if [ "${SKIP_SFT}" = "0" ]; then
  if [ -f "${SFT_PARQUET}" ]; then
    say "STAGE 2/3: 启动 S3-teacher --fp32-master 60 步探针"
    mkdir -p "${ROOT}/results/s3_teacher_fp32_probe"
    cd "${REPO}"
    "${V}/bin/python" scripts/sft_tool.py \
      --data "${SFT_PARQUET}" \
      --model "${ROOT}/data/models/Qwen3-1.7B" \
      --out "${ROOT}/checkpoints/sft_teacher_fp32_60" \
      --epochs 2 --max-steps 60 --lr 5e-5 --batch-size 4 --grad-accum 8 \
      --fp32-master --log-every 10 --probe-every 20 --probe-n 5 \
      --probe-data "${ROOT}/data/datasets/musttool.jsonl" \
      > "${ROOT}/results/s3_teacher_fp32_probe/train_probe.log" 2>&1 \
      && say "STAGE 2/3 完成: s3_teacher_fp32_probe" \
      || say "!! STAGE 2/3 失败（看 train_probe.log）"
  else
    say "跳过 STAGE 2/3：未找到 ${SFT_PARQUET}（开机前请先 scp 上去）"
  fi
fi

# 3) Stage 3: Qwen3-4B MATH-500 eval-only 2 格（纯 CoT vs cot_first）
if [ "${SKIP_4B}" = "0" ]; then
  say "等待 Qwen3-4B 下载完成..."
  for i in $(seq 1 60); do
    if [ -f "${ROOT}/data/models/Qwen3-4B/config.json" ] && \
       ( [ -f "${ROOT}/logs/DL_4B_DONE" ] || ! pgrep -f "[d]l_qwen4b.sh" >/dev/null 2>&1 ); then
      break
    fi
    sleep 20
  done

  if [ -f "${ROOT}/data/models/Qwen3-4B/config.json" ]; then
    say "STAGE 3/3: 评测 Qwen3-4B MATH-500 (纯 CoT vs cot_first)"
    mkdir -p "${ROOT}/results/eval_4b_math500"
    cd "${REPO}"
    "${V}/bin/python" scripts/eval_zeroshot.py \
      --data "${ROOT}/data/datasets/math500_test.jsonl" --dataset math \
      --model "${ROOT}/data/models/Qwen3-4B" \
      --max-tokens 2048 --gpu-memory-utilization 0.85 \
      --out "${ROOT}/results/eval_4b_math500/math500_zeroshot_cot.jsonl" \
      >> "${ROOT}/results/eval_4b_math500/eval.log" 2>&1 \
      && say "4B 纯 CoT 评测完成" || say "!! 4B 纯 CoT 评测失败"

    "${V}/bin/python" scripts/eval_react.py \
      --data "${ROOT}/data/datasets/math500_test.jsonl" --dataset math \
      --model "${ROOT}/data/models/Qwen3-4B" \
      --max-turns 4 --max-tokens 2048 --max-model-len 8192 \
      --prompt-variant cot_first --gpu-memory-utilization 0.85 \
      --out "${ROOT}/results/eval_4b_math500/math500_cot_first.jsonl" \
      >> "${ROOT}/results/eval_4b_math500/eval.log" 2>&1 \
      && say "4B cot_first 评测完成" || say "!! 4B cot_first 评测失败"
  else
    say "!! STAGE 3/3 跳过：Qwen3-4B 未下载就绪"
  fi
fi

say "阶段 3.8 收官实验链全部结束"
echo "FINALE_DONE $(date '+%F %T')" > "${ROOT}/logs/FINALE_ALL_DONE"
