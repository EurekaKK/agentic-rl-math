#!/usr/bin/env bash
# 抢卡 → 装环境 → 从 Drive 拉 E8 权重 → 启动训练，然后**立即返回**（训练跑在远端）。
# 特意设计成前台可跑：本地辅助进程反复被杀（2026-12-02 连续三次），
# 所以把「抢卡+启动」放在一次调用里做完，之后只依赖远端进程和 automation 巡检。
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
RT="python3 ${REPO}/scripts/colab/runtime.py"
RUN=${RUN:-grpo_tool_c}
STEPS=${STEPS:-20}
CALL_COST=${CALL_COST:-0.0}
MANIFEST=${REPO}/results/day42/e8_manifest.json
OUT=${REPO}/results/${RUN}
MAX_ROUNDS=${MAX_ROUNDS:-12}     # 12 轮 × 3 规格 × ~45s ≈ 27 分钟，和 bash 调用超时对齐
mkdir -p "${OUT}/logs"
say() { printf '== [%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }
run() { $RT run "${RUNTIME}" "$1"; }

RUNTIME=$($RT list 2>/dev/null | awk 'NF{print $1; exit}')
for round in $(seq 1 "${MAX_ROUNDS}"); do
  [ -n "${RUNTIME}" ] && break
  for spec in L4/STANDARD A100/STANDARD G4/STANDARD; do
    out=$($RT create "${spec}" 2>&1 | tail -1)
    say "r${round} ${spec} → ${out:0:50}"
    case "${out}" in *成功*) RUNTIME=$($RT list | awk 'NF{print $1; exit}'); break 2;; esac
    sleep 8
  done
  sleep 20
done
[ -n "${RUNTIME}" ] || { echo "NO_CARD"; exit 2; }
echo "${RUNTIME}" > "${OUT}/runtime.txt"
say "抢到 ${RUNTIME}"

bash "${REPO}/scripts/colab/make_bundle.sh" >/dev/null
$RT upload "${RUNTIME}" "${REPO}/results/colab/agentic_rl.tgz" content/agentic_rl.tgz
run "tar -xzf /content/agentic_rl.tgz -C /content 2>/dev/null; echo code-ok"
say "装环境"
run "mkdir -p /content/logs && setsid nohup bash /content/agentic_rl/scripts/colab/setup_colab.sh > /content/logs/setup_detached.log 2>&1 < /dev/null & echo started"
for _ in $(seq 1 40); do
  sleep 30
  run "grep -q '完成 ====' /content/logs/setup_detached.log && echo DONE" 2>/dev/null | grep -q DONE && break
done
run "test -x /content/venv/bin/python && echo VENV_OK"

say "从 Drive 拉 E8 权重"
run "/content/venv/bin/python -c 'import gdown' 2>/dev/null || uv pip install --python /content/venv/bin/python -q gdown"
$RT upload "${RUNTIME}" "${REPO}/scripts/colab/fetch_drive.py" content/fetch_drive.py
$RT upload "${RUNTIME}" "${MANIFEST}" content/e8_manifest.json
run "mkdir -p /content/models/e8_init && /content/venv/bin/python /content/fetch_drive.py --manifest /content/e8_manifest.json /content/models/e8_init"
LOCAL=$(wc -c < "${REPO}/results/grpo_tool_e8c/hf/global_step_100/model.safetensors" | tr -d ' ')
REMOTE=$(run "wc -c < /content/models/e8_init/model.safetensors 2>/dev/null" | tr -d '[:space:]')
say "权重 local=${LOCAL} remote=${REMOTE:-0}"
[ "${REMOTE}" = "${LOCAL}" ] || { echo "WEIGHTS_BAD"; exit 3; }

run "cd /content/agentic_rl && /content/venv/bin/python scripts/build_mix_data.py --gsm data/processed/gsm8k_train_tool.parquet --math data/processed/math_train_tool.parquet --musttool data/datasets/musttool.jsonl --musttool-repeat 32 --out data/processed/mix_train_tool.parquet 2>&1 | tail -1"

# 关键改动：训练一结束就在**远端**立刻合并成 HF 权重，不等本地脚本。
# 这样只要远端训练跑完，产物就是可直接加载的格式；谁在什么时候拉都不会丢。
CHAIN="bash scripts/colab/train_colab.sh > /content/logs/launcher_${RUN}.log 2>&1; PYTHONPATH=/content/agentic_rl/src /content/venv/bin/python -m verl.model_merger merge --backend fsdp --local_dir /content/checkpoints/${RUN}/global_step_${STEPS}/actor --target_dir /content/results/hf_${RUN}/global_step_${STEPS} > /content/logs/merge_chain_${RUN}.log 2>&1; echo chain-done > /content/logs/chain_${RUN}.done"

say "启动训练 STEPS=${STEPS} SAVE_FREQ=5（训练后自动合并）"
$RT run "${RUNTIME}" "cd /content/agentic_rl && setsid nohup env MODEL=/content/models/e8_init STEPS=${STEPS} TRAIN_BS=32 MINI_BS=16 SAVE_FREQ=5 SELECTIVE_REWARD_WEIGHT=1.0 SELECTIVE_PENALTY_RATIO=1.0 CALL_COST=${CALL_COST} TOOL_REWARD_WEIGHT=0.0 REWARD_DEBUG=1 TRAIN_FILES=/content/agentic_rl/data/processed/mix_train_tool.parquet RUN=${RUN} CKPT_SYNC=0 AUTO_FINISH=0 bash -c '${CHAIN}' > /dev/null 2>&1 < /dev/null & echo launched"
sleep 90
run "ps aux | grep -c '[m]ain_ppo'; cat /tmp/reward_debug.txt 2>/dev/null | head -1"
echo "STARTED ${RUNTIME}"
