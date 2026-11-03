#!/bin/bash
# 拉 Day 22 要读的 verl 文件（v0.9.1），存到被 .gitignore 忽略的 third_party/verl-read/。
# 不克隆整个仓库：verl 很大，读这几天只需要这几个文件。
set -euo pipefail
TAG=${1:-v0.9.1}
BASE=https://raw.githubusercontent.com/verl-project/verl/${TAG}
DEST=$(cd "$(dirname "$0")/../.." && pwd)/third_party/verl-read
mkdir -p "$DEST"

FILES=(
  "verl/trainer/ppo/core_algos.py"
  "verl/utils/dataset/rl_dataset.py"
  "verl/utils/reward_score/gsm8k.py"
  "verl/workers/reward_manager/naive.py"
  "verl/trainer/config/ppo_trainer.yaml"
  "examples/data_preprocess/gsm8k.py"
  "examples/grpo_trainer/run_qwen3_4b_fsdp.sh"
)

for f in "${FILES[@]}"; do
  out="$DEST/$(echo "$f" | tr '/' '_')"
  code=$(curl -sL --max-time 60 -o "$out" -w "%{http_code}" "$BASE/$f")
  printf "%s  %5s lines  %s\n" "$code" "$(wc -l < "$out")" "$f"
  [ "$code" = "200" ] || { echo "下载失败：$f"; exit 1; }
done

echo "文件在 $DEST"
