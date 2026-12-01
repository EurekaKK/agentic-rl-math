#!/usr/bin/env bash
# C 第二版：API 抢卡（L4 优先）→ 装环境 → 从 Drive 按 id 拉 E8 权重 → 训练 20 步 → 评测。
#
#   bash scripts/colab/run_c2.sh
#
# 和上一版的差别：
# 1) 不再上传 3.2 GB 权重（50 分钟），改成 gdown 按 file id 从 Drive 拉（~90 秒）；
# 2) SAVE_FREQ=5，被回收最多丢 42 分钟；
# 3) 训练结束自动合并 + 评 musttool 200 / GSM8K，然后删实例。
set -uo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
RT="python3 ${REPO}/scripts/colab/runtime.py"
RUN=${RUN:-grpo_tool_c}
STEPS=${STEPS:-20}
W=${W:-1.0}
RATIO=${RATIO:-1.0}
MANIFEST=${MANIFEST:-${REPO}/results/day42/e8_manifest.json}
OUT=${OUT:-${REPO}/results/${RUN}}
SPECS=${SPECS:-"L4/STANDARD A100/STANDARD G4/STANDARD"}
ROUNDS=${ROUNDS:-40}
mkdir -p "${OUT}/logs"

say() { printf '== [%s] %s\n' "$(date '+%m-%d %H:%M:%S')" "$*"; }
run() { $RT run "${RUNTIME}" "$1"; }

curl -s -o /dev/null -m 15 https://oauth2.googleapis.com/token || { echo "!! Google 不通"; exit 1; }

# --- 1. 抢卡 ---------------------------------------------------------------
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

# --- 2. 代码 + 环境 -------------------------------------------------------
bash "${REPO}/scripts/colab/make_bundle.sh" >/dev/null
$RT upload "${RUNTIME}" "${REPO}/results/colab/agentic_rl.tgz" content/agentic_rl.tgz
run "tar -xzf /content/agentic_rl.tgz -C /content 2>/dev/null; echo code-ok"
if ! run "test -x /content/venv/bin/python && test -f /content/models/Qwen3-1.7B/config.json && echo READY" | grep -q READY; then
  say "装环境（约 5–8 分钟）"
  run "mkdir -p /content/logs && setsid nohup bash /content/agentic_rl/scripts/colab/setup_colab.sh > /content/logs/setup_detached.log 2>&1 < /dev/null & echo started"
  for _ in $(seq 1 40); do
    sleep 30
    run "grep -q '完成 ====' /content/logs/setup_detached.log && echo DONE" 2>/dev/null | grep -q DONE && break
  done
fi
run "test -x /content/venv/bin/python && echo VENV_OK"

# --- 3. 从 Drive 按 file id 拉 E8 权重（90 秒，替代 50 分钟上传）----------
INIT_REMOTE=/content/models/e8_init
if ! run "test -f ${INIT_REMOTE}/model.safetensors && echo HAVE" | grep -q HAVE; then
  say "从 Drive 按 id 拉 E8 权重"
  run "/content/venv/bin/python -c 'import gdown' 2>/dev/null || uv pip install --python /content/venv/bin/python -q gdown"
  $RT upload "${RUNTIME}" "${REPO}/scripts/colab/fetch_drive.py" content/fetch_drive.py
  $RT upload "${RUNTIME}" "${MANIFEST}" content/e8_manifest.json
  run "mkdir -p ${INIT_REMOTE} && /content/venv/bin/python /content/fetch_drive.py --manifest /content/e8_manifest.json ${INIT_REMOTE}"
fi
LOCAL_BYTES=$(wc -c < "${REPO}/results/grpo_tool_e8c/hf/global_step_100/model.safetensors" | tr -d ' ')
REMOTE_BYTES=$(run "wc -c < ${INIT_REMOTE}/model.safetensors 2>/dev/null" | tr -d '[:space:]')
say "E8 权重 local=${LOCAL_BYTES} remote=${REMOTE_BYTES:-0}"
[ "${REMOTE_BYTES}" = "${LOCAL_BYTES}" ] || { echo "!! 权重不完整"; exit 1; }

# --- 4. 混合训练集 -------------------------------------------------------
run "cd /content/agentic_rl && /content/venv/bin/python scripts/build_mix_data.py --gsm data/processed/gsm8k_train_tool.parquet --math data/processed/math_train_tool.parquet --musttool data/datasets/musttool.jsonl --musttool-repeat 32 --out data/processed/mix_train_tool.parquet 2>&1 | tail -2"

# --- 5. 训练（20 步，SAVE_FREQ=5）----------------------------------------
say "启动 C：STEPS=${STEPS} W=${W} RATIO=${RATIO} SAVE_FREQ=5"
TRAIN_CMD="cd /content/agentic_rl && setsid nohup env MODEL=${INIT_REMOTE} STEPS=${STEPS} TRAIN_BS=32 MINI_BS=16 SAVE_FREQ=5 SELECTIVE_REWARD_WEIGHT=${W} SELECTIVE_PENALTY_RATIO=${RATIO} TOOL_REWARD_WEIGHT=0.0 REWARD_DEBUG=1 TRAIN_FILES=/content/agentic_rl/data/processed/mix_train_tool.parquet RUN=${RUN} CKPT_SYNC=0 AUTO_FINISH=0 bash scripts/colab/train_colab.sh > /content/logs/launcher_${RUN}.log 2>&1 < /dev/null & echo launched"
$RT run "${RUNTIME}" "${TRAIN_CMD}"
sleep 120
run "tail -n 3 /content/logs/launcher_${RUN}.log 2>/dev/null; cat /tmp/reward_debug.txt 2>/dev/null | head -2"

# --- 6. 训练中监控 + 结束后收尾（合并/评测/删实例）-----------------------
nohup python3 "${REPO}/scripts/colab/launch_detached.py" bash -c \
  "cd ${REPO} && bash scripts/colab/monitor_train.sh '${RUNTIME}' ${RUN} 300 > /tmp/mon_${RUN}.log 2>&1" >/dev/null 2>&1 &

RUNTIME="${RUNTIME}" RUN="${RUN}" STEPS="${STEPS}" bash "${REPO}/scripts/colab/finish_c.sh"
