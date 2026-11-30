#!/usr/bin/env bash
# C 路线：以 E8（已会调工具）为初始点，用「惩罚与答题奖励同级」的奖励继续训 100 步。
#
#   RUNTIME=runtimes/xxx bash scripts/colab/run_c.sh
#
# 为什么不是从 base 冷启动：S3 三轮实验（老师轨迹 4044 条、lr 5e-5/2e-4、2/3 epoch）
# 全部学不会发 <tool_call>（训练中生成探针 0/3）。E8 已经把「会调工具」这件事做好了，
# 唯一缺的是「不该调时别调」——那是减法，不需要从零学格式。
#
# 与 E8 的唯一差别：SELECTIVE_REWARD_WEIGHT 0.2 → 1.0、PENALTY_RATIO 保持 1.0，
# 即「该调没调 −1.0」「不该调却调了 −1.0」与「答对 +1.0」同量级。
set -uo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
RT="python3 ${REPO}/scripts/colab/runtime.py"
RUNTIME=${RUNTIME:?需要 RUNTIME=runtimes/xxx}
INIT_LOCAL=${INIT_LOCAL:-${REPO}/results/grpo_tool_e8c/hf/global_step_100}
INIT_REMOTE=${INIT_REMOTE:-/content/models/e8_init}
RUN=${RUN:-grpo_tool_c}
STEPS=${STEPS:-100}
W=${W:-1.0}
RATIO=${RATIO:-1.0}
OUT=${OUT:-${REPO}/results/${RUN}}
mkdir -p "${OUT}/logs"

say() { printf '== [%s] %s\n' "$(date '+%m-%d %H:%M:%S')" "$*"; }
run() { $RT run "${RUNTIME}" "$1"; }

say "起点权重 ${INIT_LOCAL}（$(du -sh "${INIT_LOCAL}" | cut -f1)）"

# 1. 代码（每次刷新，避免远程跑旧脚本）+ 环境
bash "${REPO}/scripts/colab/make_bundle.sh" >/dev/null
$RT upload "${RUNTIME}" "${REPO}/results/colab/agentic_rl.tgz" content/agentic_rl.tgz
run "tar -xzf /content/agentic_rl.tgz -C /content 2>/dev/null; echo code-ok"
if ! run "test -x /content/venv/bin/python && test -f /content/models/Qwen3-1.7B/config.json && echo READY" | grep -q READY; then
  say "装环境（约 5 分钟）"
  run "mkdir -p /content/logs && setsid nohup bash /content/agentic_rl/scripts/colab/setup_colab.sh > /content/logs/setup_detached.log 2>&1 < /dev/null & echo started"
  for _ in $(seq 1 40); do
    sleep 30
    run "grep -q '完成 ====' /content/logs/setup_detached.log && echo DONE" 2>/dev/null | grep -q DONE && break
  done
fi
run "test -x /content/venv/bin/python && echo VENV_OK"

# 2. 传 E8 权重（3.2 GB，约 36 分钟；分块上传）
if ! run "test -f ${INIT_REMOTE}/model.safetensors && echo HAVE" | grep -q HAVE; then
  say "上传起点权重（分块）"
  run "mkdir -p ${INIT_REMOTE}"
  for f in config.json generation_config.json tokenizer.json tokenizer_config.json \
           vocab.json merges.txt chat_template.jinja model.safetensors; do
    [ -f "${INIT_LOCAL}/${f}" ] || continue
    $RT upload "${RUNTIME}" "${INIT_LOCAL}/${f}" "${INIT_REMOTE#/}/${f}"
  done
fi
LOCAL_BYTES=$(wc -c < "${INIT_LOCAL}/model.safetensors" | tr -d ' ')
REMOTE_BYTES=$(run "wc -c < ${INIT_REMOTE}/model.safetensors 2>/dev/null" | tr -d '[:space:]')
say "权重大小 local=${LOCAL_BYTES} remote=${REMOTE_BYTES:-0}"
if [ "${REMOTE_BYTES}" != "${LOCAL_BYTES}" ]; then
  echo "!! 远端权重不完整（可能上传被截断），中止；先删远端文件再重跑本脚本"
  exit 1
fi

# 3. 混合训练集（musttool 30%，与 E7/E8 同一份构造）
say "构建 mix_train_tool.parquet"
run "cd /content/agentic_rl && /content/venv/bin/python scripts/build_mix_data.py --gsm data/processed/gsm8k_train_tool.parquet --math data/processed/math_train_tool.parquet --musttool data/datasets/musttool.jsonl --musttool-repeat 32 --out data/processed/mix_train_tool.parquet 2>&1 | tail -2"

# 4. 开训
say "启动 C：STEPS=${STEPS} W=${W} RATIO=${RATIO}"
TRAIN_CMD="cd /content/agentic_rl && setsid nohup env MODEL=${INIT_REMOTE} STEPS=${STEPS} TRAIN_BS=32 MINI_BS=16 SAVE_FREQ=20 SELECTIVE_REWARD_WEIGHT=${W} SELECTIVE_PENALTY_RATIO=${RATIO} TOOL_REWARD_WEIGHT=0.0 REWARD_DEBUG=1 TRAIN_FILES=/content/agentic_rl/data/processed/mix_train_tool.parquet RUN=${RUN} CKPT_SYNC=0 AUTO_FINISH=0 bash scripts/colab/train_colab.sh > /content/logs/launcher_${RUN}.log 2>&1 < /dev/null & echo launched"
$RT run "${RUNTIME}" "${TRAIN_CMD}"

sleep 120
run "tail -n 4 /content/logs/launcher_${RUN}.log 2>/dev/null; cat /tmp/reward_debug.txt 2>/dev/null | head -2"

say "进入监控"
exec bash "${REPO}/scripts/colab/monitor_train.sh" "${RUNTIME}" "${RUN}" 180
