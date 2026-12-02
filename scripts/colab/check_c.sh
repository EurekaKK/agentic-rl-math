#!/usr/bin/env bash
# 单趟检查（给 Orca automation 每 10 分钟调用一次）：不等待、可重入。
#   训练中 → 打印进度退出；训练结束 → 合并 → 评测 → 拉回 → 删实例。
RUNTIME=${RUNTIME:-$(cat "$(dirname "$0")/../../results/grpo_tool_c/runtime.txt" 2>/dev/null)}
[ -n "${RUNTIME}" ] || { echo "没有 runtime（训练未开始或已被回收）"; exit 0; }
STEP=$(cat "$(dirname "$0")/../../results/grpo_tool_c/step" 2>/dev/null || echo 20)
if pgrep -f "[f]inish_c.sh" >/dev/null; then echo "finish_c.sh 正在跑，跳过"; exit 0; fi
