#!/usr/bin/env bash
# S3 冷启动 SFT（用 deepseek 老师合成的轨迹）上机：装环境 → 传数据 → 全参 SFT → 拉回权重。
#
#   RUNTIME=runtimes/xxx bash scripts/colab/run_s3_teacher.sh
#
# 和旧的 `run_s3.sh` 的区别只在**数据来源**：旧的是「我们自己的 greedy CoT + 规则插入调用」，
# 新的是「deepseek-v4.1-flash 现场跑工具生成的真多轮轨迹」（见 scripts/synth_teacher_traces.py）。
# 训练器仍是自写的 `scripts/sft_tool.py`——verl 0.9.1 的 sft_trainer 与装着的 transformers
# 不兼容，import 就炸（见 scripts/sft_tool.py 头注释）。
#
# 权重一定要拉回本地：Colab runtime 会被回收，SFT 3.3GB 权重随会话一起消失（2026-11-21 踩过）。
set -uo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
RT="python3 ${REPO}/scripts/colab/runtime.py"
RUNTIME=${RUNTIME:?需要 RUNTIME=runtimes/xxx}
DATA_DIR=${DATA_DIR:-${REPO}/data/processed/sft}
PREFIX=${PREFIX:-sft_tool_coldstart}
EPOCHS=${EPOCHS:-3}
# lr 从 5e-5 提到 2e-4：上一轮 242 步真实 loss 只从 7.8 降到 2.1（日志显示 0.26 是少乘
# 了 grad_accum），根本没学会发 <tool_call>。2026-11-30 第二轮
LR=${LR:-2e-4}
MAX_LEN=${MAX_LEN:-4096}
# L4 只有 22 GB：全参 1.7B 的 bf16 权重+梯度+AdamW 状态就要 ~13.6 GB，batch 8×max_len 4096
# 在 backward 时直接 OOM（2026-11-30 17:45 实测）。降 batch、加 grad-accum 保持等效 batch 32。
BATCH_SIZE=${BATCH_SIZE:-4}
GRAD_ACCUM=${GRAD_ACCUM:-8}
OUT_LOCAL=${OUT_LOCAL:-${REPO}/results/s3_teacher/hf_sft}

say() { echo "== [$(date '+%H:%M:%S')] $* =="; }
run() { $RT run "${RUNTIME}" "$1"; }

curl -s -o /dev/null -m 15 https://oauth2.googleapis.com/token || { echo "!! 网络不通"; exit 1; }
[ -f "${DATA_DIR}/${PREFIX}_train.parquet" ] || {
  echo "!! 缺数据 ${DATA_DIR}/${PREFIX}_train.parquet（先跑 scripts/build_sft_tool_parquet.py）"; exit 1; }
say "数据：$(du -sh "${DATA_DIR}/${PREFIX}_train.parquet" | cut -f1) train + $(du -sh "${DATA_DIR}/${PREFIX}_val.parquet" | cut -f1) val"

# SFT_WAIT_ONLY=1：远端已在训，只等产物 + 拉回（复跑用，避免再起一个进程把卡挤爆）
WAIT_ONLY=${SFT_WAIT_ONLY:-0}

if [ "${WAIT_ONLY}" = "1" ]; then
  say "SFT_WAIT_ONLY=1：跳过装环境/传数据/启动，直接等远端产物"
else

# 1. 代码 + 环境
bash "${REPO}/scripts/colab/make_bundle.sh" >/dev/null
# 代码包**每次都要重传**：只判「目录存在」会让远端一直跑旧脚本。
# 2026-11-30 就因此浪费一轮：远端 sft_tool.py 没有 --probe-every 参数，启动即报错。
# 解包只覆盖代码（7 MB），不碰 /content/data 与 /content/checkpoints。
bash "${REPO}/scripts/colab/make_bundle.sh" >/dev/null
$RT upload "${RUNTIME}" "${REPO}/results/colab/agentic_rl.tgz" content/agentic_rl.tgz
run "tar -xzf /content/agentic_rl.tgz -C /content 2>/dev/null; grep -c 'probe-every' /content/agentic_rl/scripts/sft_tool.py"
if ! run "test -x /content/venv/bin/python && echo V" | grep -q V; then
  say "装环境（约 3–8 分钟）"
  run "mkdir -p /content/logs && setsid nohup bash /content/agentic_rl/scripts/colab/setup_colab.sh > /content/logs/setup_detached.log 2>&1 < /dev/null & echo started"
  for _ in $(seq 1 40); do
    sleep 30
    run "grep -q '完成 ====' /content/logs/setup_detached.log && echo DONE" 2>/dev/null | grep -q DONE && break
  done
fi
run "test -x /content/venv/bin/python && echo VENV_OK"

# 2. 传数据
run "mkdir -p /content/data/sft"
# sft_tool.py 只吃 train（没有 --val-data），val 仍传上去留作后续评测/自查
for f in "${PREFIX}_train.parquet" "${PREFIX}_val.parquet"; do
  [ -f "${DATA_DIR}/${f}" ] || continue
  if ! run "test -f /content/data/sft/${f} && echo HAVE" | grep -q HAVE; then
    $RT upload "${RUNTIME}" "${DATA_DIR}/${f}" "content/data/sft/${f}"
  fi
done
run "ls -lh /content/data/sft/"

# 3. 全参 SFT
say "启动 SFT（${EPOCHS} epoch，lr ${LR}，batch ${BATCH_SIZE}×accum ${GRAD_ACCUM}）"
run "cd /content/agentic_rl && setsid nohup env PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /content/venv/bin/python scripts/sft_tool.py --data /content/data/sft/${PREFIX}_train.parquet --model /content/models/Qwen3-1.7B --out /content/checkpoints/sft_tool_teacher --epochs ${EPOCHS} --lr ${LR} --batch-size ${BATCH_SIZE} --grad-accum ${GRAD_ACCUM} --max-len ${MAX_LEN} --log-every 20 --probe-every 20 --probe-n 3 > /content/logs/sft_teacher.log 2>&1 < /dev/null & echo launched"

sleep 90
run "tail -n 5 /content/logs/sft_teacher.log 2>/dev/null || echo '(日志还没出来)'"

fi  # WAIT_ONLY

# 4. 等训练结束，然后把权重拉回本地
say "等待 SFT 完成（Ctrl-C 不会杀掉远端进程）"
for _ in $(seq 1 120); do
  sleep 60
  run "tail -n 1 /content/logs/sft_teacher.log 2>/dev/null | cut -c1-110"
  if run "test -f /content/checkpoints/sft_tool_teacher/config.json && echo DONE" | grep -q DONE; then
    break
  fi
  # 远端进程挂了要立刻退，不能盲等 2 小时（2026-11-30 OOM 后白等）。
  # 注意必须同时确认进程不在：日志可能被另一个并存进程的 Traceback 污染
  # （2026-11-30 18:02 误判：4496 正常训练，日志里却有另一个进程的 OOM 栈）。
  alive=$(run "pgrep -f '[s]ft_tool.py' >/dev/null && echo ALIVE" | tr -d '[:space:]')
  if [ "${alive}" != "ALIVE" ] && run "grep -q 'Traceback' /content/logs/sft_teacher.log && echo CRASH" | grep -q CRASH; then
    say "!! 远端 SFT 进程报错退出（见 /content/logs/sft_teacher.log）"
    break
  fi
done

if run "test -f /content/checkpoints/sft_tool_teacher/model.safetensors && echo OK" | grep -q OK; then
  say "拉回权重（3.3 GB，约 6 分钟）"
  mkdir -p "${OUT_LOCAL}"
  for f in config.json generation_config.json tokenizer.json tokenizer_config.json \
           vocab.json merges.txt chat_template.jinja model.safetensors; do
    run "test -f /content/checkpoints/sft_tool_teacher/${f} && echo Y" | grep -q Y || continue
    $RT download "${RUNTIME}" "content/checkpoints/sft_tool_teacher/${f}" "${OUT_LOCAL}/${f}" || true
  done
  du -sh "${OUT_LOCAL}"
  say "完成。权重在 ${OUT_LOCAL}"
else
  echo "!! SFT 没产出权重，看 /content/logs/sft_teacher.log"
  exit 1
fi
