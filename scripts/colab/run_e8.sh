#!/usr/bin/env bash
# E8：对称惩罚 140 步。抢卡 → 装环境 → 建混合训练集 → 开训 → 持续监控。
#
#   bash scripts/colab/run_e8.sh
#
# 设计要点
# - 只接受能真训的卡：A100/STANDARD 或 L4/STANDARD。T4（15 GB 显存 / 无 bf16 / 2–8 核）
#   跑 1.7B 的 GRPO 会慢一个数量级，宁可等着。
# - 卡池随时段变化，`NO_RUNTIMES` 是常态，所以内置排队重试。
# - 抢到卡后全自动：传包 → setup → mix 数据 → 开训 → monitor（每个 checkpoint 合并 + 拉回）。
# - 训练用 SELECTIVE_PENALTY_RATIO=1.0（对称惩罚），其余超参和 Day 41 的 sel140mix 完全一致，
#   这样两组的唯一变量就是惩罚量级。
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
RT="python3 ${REPO}/scripts/colab/runtime.py"
RUN=${RUN:-grpo_tool_e8}
STEPS=${STEPS:-140}
ROUNDS=${ROUNDS:-20}
SPECS=${SPECS:-"A100/STANDARD L4/STANDARD"}

say() { echo "== [$(date '+%H:%M:%S')] $* =="; }

curl -s -o /dev/null -m 15 https://oauth2.googleapis.com/token \
  || { echo "!! Google 不通，先开代理"; exit 1; }

# ---------------------------------------------------------------------------
# 1. 抢卡（复用已有的 A100/L4，避免重复开）
# ---------------------------------------------------------------------------
# 允许直接指定（例如用自己在浏览器里开的 G4）：RUNTIME=runtimes/xxx bash run_e8.sh
RUNTIME=${RUNTIME:-}
if [ -z "${RUNTIME}" ]; then
while [ -z "${RUNTIME}" ] && IFS= read -r line; do
  case "${line}" in
    *A100*|*L4*) RUNTIME=$(echo "${line}" | awk '{print $1}') ;;
  esac
done < <($RT list 2>/dev/null || true)
fi

if [ -n "${RUNTIME}" ]; then
  say "复用已有 runtime ${RUNTIME}"
else
  for round in $(seq 1 "${ROUNDS}"); do
    for spec in ${SPECS}; do
      out=$($RT create "${spec}" 2>&1 | tail -1)
      say "r${round} ${spec} → ${out:0:70}"
      case "${out}" in
        *成功*) RUNTIME=$($RT list | awk 'NF{print $1; exit}'); break 2 ;;
      esac
      sleep 15
    done
    sleep 45
  done
fi

[ -n "${RUNTIME}" ] || { echo "!! 排了 ${ROUNDS} 轮都没拿到 A100/L4，稍后重跑本脚本"; exit 1; }
say "使用 ${RUNTIME}"

# ---------------------------------------------------------------------------
# 2. 代码包 + 环境
# ---------------------------------------------------------------------------
bash "${REPO}/scripts/colab/make_bundle.sh" >/dev/null
$RT upload "${RUNTIME}" "${REPO}/results/colab/agentic_rl.tgz" content/agentic_rl.tgz
$RT run "${RUNTIME}" "tar -xzf /content/agentic_rl.tgz -C /content 2>/dev/null; ls /content/agentic_rl | head -2"

if ! $RT run "${RUNTIME}" "test -x /content/venv/bin/python && echo V" | grep -q V; then
  say "后台装环境（约 5–10 分钟）"
  $RT run "${RUNTIME}" "mkdir -p /content/logs && setsid nohup bash /content/agentic_rl/scripts/colab/setup_colab.sh > /content/logs/setup_detached.log 2>&1 < /dev/null & echo started"
  for _ in $(seq 1 45); do
    sleep 30
    $RT run "${RUNTIME}" "grep -q '完成 ====' /content/logs/setup_detached.log && echo DONE" 2>/dev/null | grep -q DONE && break
    $RT run "${RUNTIME}" "tail -n 1 /content/logs/setup_detached.log" 2>/dev/null | tail -1
  done
fi
$RT run "${RUNTIME}" "test -x /content/venv/bin/python && echo VENV_OK"

# ---------------------------------------------------------------------------
# 3. 混合训练集（musttool 30%，和 Day 41 同一份构造方式）
# ---------------------------------------------------------------------------
say "构建 mix_train_tool.parquet"
$RT run "${RUNTIME}" "cd /content/agentic_rl && /content/venv/bin/python scripts/build_mix_data.py --gsm data/processed/gsm8k_train_tool.parquet --math data/processed/math_train_tool.parquet --musttool data/datasets/musttool.jsonl --musttool-repeat 32 --out data/processed/mix_train_tool.parquet 2>&1 | tail -2"

# ---------------------------------------------------------------------------
# 4. 开训（对称惩罚；其余与 sel140mix 一致）
# ---------------------------------------------------------------------------
say "启动训练 ${RUN}：STEPS=${STEPS} SELECTIVE_REWARD_WEIGHT=0.2 PENALTY_RATIO=1.0"
# 注意：$RT run 的第二个参数是「一整条命令」，不能再嵌一层双引号——
# 之前写成 "${RUNTIME} \"cd ...\"" 会把 runtime 名和命令拼成一个 argv，直接 IndexError。
TRAIN_CMD="cd /content/agentic_rl && setsid nohup env STEPS=${STEPS} TRAIN_BS=32 MINI_BS=16 SAVE_FREQ=20 SELECTIVE_REWARD_WEIGHT=0.2 SELECTIVE_PENALTY_RATIO=1.0 TOOL_REWARD_WEIGHT=0.0 REWARD_DEBUG=1 TRAIN_FILES=/content/agentic_rl/data/processed/mix_train_tool.parquet RUN=${RUN} CKPT_SYNC=0 AUTO_FINISH=0 bash scripts/colab/train_colab.sh > /content/logs/launcher_${RUN}.log 2>&1 < /dev/null & echo launched"
$RT run "${RUNTIME}" "${TRAIN_CMD}"

sleep 90
$RT run "${RUNTIME}" "tail -n 5 /content/logs/launcher_${RUN}.log 2>/dev/null; cat /tmp/reward_debug.txt 2>/dev/null | head -2"

# ---------------------------------------------------------------------------
# 5. 监控（每个 checkpoint 合并 + 拉回本地）
# ---------------------------------------------------------------------------
say "进入监控循环"
exec bash "${REPO}/scripts/colab/monitor_train.sh" "${RUNTIME}" "${RUN}" 180
