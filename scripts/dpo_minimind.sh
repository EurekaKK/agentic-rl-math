#!/usr/bin/env bash
# Day 13：MiniMind DPO，从 Day 11 的 full_sft_768.pth 出发，policy 和 reference 都用它初始化。
# 在服务器上用 llm 环境运行，额外参数会原样传给 train_dpo.py。
# 用法：bash scripts/dpo_minimind.sh [--learning_rate 1e-6] [--save_weight dpo_lr1e-6] ...
set -euo pipefail

REPO=/home/zhangke/workspace/eureka/repos/llm
DATA=/home/zhangke/datasets/external/minimind_dataset/dpo.jsonl
CKPT=/home/zhangke/checkpoints/eureka/llm/minimind

export HF_ENDPOINT=https://hf-mirror.com
export PYTHONUNBUFFERED=1
mkdir -p "$CKPT/out" "$CKPT/resume"

# 和 Day 12 一样：脚本里的相对路径以 trainer/ 为准，checkpoints 和 out 用软链接指到服务器目录。
cd "$REPO/third_party/minimind/trainer"
ln -sfn "$CKPT/resume" ../checkpoints
ln -sfn "$CKPT/out" ../out

nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv

# max_seq_len 1024：随机抽样 2000 对统计，chosen/rejected 的 token 数中位数 549、95% 分位 973，只截断约 2.9%。
python train_dpo.py \
  --data_path "$DATA" \
  --save_dir "$CKPT/out" \
  --from_weight full_sft \
  --max_seq_len 1024 \
  --epochs 1 \
  --batch_size 4 \
  --beta 0.15 \
  --log_interval 20 \
  --save_interval 1000 \
  "$@"
