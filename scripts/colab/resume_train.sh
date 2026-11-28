#!/usr/bin/env bash
# 从已有的 HF checkpoint 续训（Colab 运行时被回收后的恢复路径）。
#
#   RUNTIME=runtimes/xxx HF_LOCAL=results/grpo_tool_e8/hf/global_step_40 \
#     STEPS=100 RUN=grpo_tool_e8c bash scripts/colab/resume_train.sh
#
# 为什么是「从 HF 权重续训」而不是真正的 resume：verl 的 FSDP checkpoint 含优化器状态（21 GB），
# 不在本机、也没法在 runtime 被回收后拿回来。合并后的 HF 权重（3.4 GB）一直在拉回本地，
# 所以恢复方式是把权重传上去、用 `MODEL=<hf>` 重新起训——代价是优化器状态和 KL 参考模型
# 在续训点重置一次（Day 31/33 用过同样的处理，写进 limitations）。
#
# SAVE_FREQ 默认 10：被回收最多丢 10 步（~23 分钟），而不是 20 步。
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
RT="python3 ${REPO}/scripts/colab/runtime.py"
RUNTIME=${RUNTIME:?需要 RUNTIME=runtimes/xxx}
HF_LOCAL=${HF_LOCAL:?需要 HF_LOCAL=results/.../hf/global_step_N}
STEPS=${STEPS:-100}
RUN=${RUN:-grpo_tool_e8c}
SAVE_FREQ=${SAVE_FREQ:-10}
REMOTE_MODEL=${REMOTE_MODEL:-/content/models/resume_start}

say() { echo "== [$(date '+%H:%M:%S')] $* =="; }
run() { $RT run "${RUNTIME}" "$1"; }

curl -s -o /dev/null -m 15 https://oauth2.googleapis.com/token || { echo "!! 网络不通"; exit 1; }
[ -f "${HF_LOCAL}/model.safetensors" ] || { echo "!! ${HF_LOCAL} 里没有 model.safetensors"; exit 1; }
say "续训起点 ${HF_LOCAL}（$(du -sh "${HF_LOCAL}" | cut -f1)）→ 再跑 ${STEPS} 步"

# 1. 代码 + 环境
bash "${REPO}/scripts/colab/make_bundle.sh" >/dev/null
if ! run "test -d /content/agentic_rl/src/agentic_rl && echo C" | grep -q C; then
  $RT upload "${RUNTIME}" "${REPO}/results/colab/agentic_rl.tgz" content/agentic_rl.tgz
  run "tar -xzf /content/agentic_rl.tgz -C /content 2>/dev/null; ls /content/agentic_rl | head -2"
fi
if ! run "test -x /content/venv/bin/python && echo V" | grep -q V; then
  say "装环境（约 3–8 分钟）"
  run "mkdir -p /content/logs && setsid nohup bash /content/agentic_rl/scripts/colab/setup_colab.sh > /content/logs/setup_detached.log 2>&1 < /dev/null & echo started"
  for _ in $(seq 1 40); do
    sleep 30
    run "grep -q '完成 ====' /content/logs/setup_detached.log && echo DONE" 2>/dev/null | grep -q DONE && break
  done
fi
run "test -x /content/venv/bin/python && echo VENV_OK"

# 2. 混合训练集
run "cd /content/agentic_rl && /content/venv/bin/python scripts/build_mix_data.py --gsm data/processed/gsm8k_train_tool.parquet --math data/processed/math_train_tool.parquet --musttool data/datasets/musttool.jsonl --musttool-repeat 32 --out data/processed/mix_train_tool.parquet 2>&1 | tail -2"

# 3. 传续训起点权重（3.4 GB，分块上传）
if ! run "test -f ${REMOTE_MODEL}/model.safetensors && echo HAVE" | grep -q HAVE; then
  say "上传起点权重（分块，约 10–20 分钟）"
  run "mkdir -p ${REMOTE_MODEL}"
  for f in config.json generation_config.json tokenizer.json tokenizer_config.json \
           vocab.json merges.txt chat_template.jinja model.safetensors; do
    [ -f "${REPO}/${HF_LOCAL}/${f}" ] || continue
    $RT upload "${RUNTIME}" "${REPO}/${HF_LOCAL}/${f}" "${REMOTE_MODEL#/}/${f}"
  done
fi
run "du -sh ${REMOTE_MODEL}; test -f ${REMOTE_MODEL}/model.safetensors && echo CKPT_OK"

# 4. 续训
say "启动续训 ${RUN}：${STEPS} 步，SAVE_FREQ=${SAVE_FREQ}"
TRAIN_CMD="cd /content/agentic_rl && setsid nohup env MODEL=${REMOTE_MODEL} STEPS=${STEPS} TRAIN_BS=32 MINI_BS=16 SAVE_FREQ=${SAVE_FREQ} SELECTIVE_REWARD_WEIGHT=0.2 SELECTIVE_PENALTY_RATIO=1.0 TOOL_REWARD_WEIGHT=0.0 REWARD_DEBUG=1 TRAIN_FILES=/content/agentic_rl/data/processed/mix_train_tool.parquet RUN=${RUN} CKPT_SYNC=0 AUTO_FINISH=0 bash scripts/colab/train_colab.sh > /content/logs/launcher_${RUN}.log 2>&1 < /dev/null & echo launched"
$RT run "${RUNTIME}" "${TRAIN_CMD}"

sleep 120
run "tail -n 3 /content/logs/launcher_${RUN}.log 2>/dev/null; cat /tmp/reward_debug.txt 2>/dev/null | head -2"

say "进入监控"
exec bash "${REPO}/scripts/colab/monitor_train.sh" "${RUNTIME}" "${RUN}" 180
