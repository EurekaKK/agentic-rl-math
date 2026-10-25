#!/usr/bin/env bash
# Day 12：MiniMind LoRA，从 Day 11 的 full_sft_768.pth 出发，在医疗问答数据上微调。
# 在服务器上用 llm 环境运行，额外参数会原样传给 train_lora.py。
# 用法：bash scripts/lora_minimind.sh [--epochs 3] [--lora_name lora_medical] ...
set -euo pipefail

REPO=/home/zhangke/workspace/eureka/repos/llm
DATA=/home/zhangke/datasets/external/minimind_dataset/lora_medical.jsonl
CKPT=/home/zhangke/checkpoints/eureka/llm/minimind

export HF_ENDPOINT=https://hf-mirror.com
# 输出经过 tee 管道时 Python 默认按块缓冲，日志会攒一大段才写；关掉缓冲，tail 才能实时看到。
export PYTHONUNBUFFERED=1
mkdir -p "$CKPT/out" "$CKPT/resume"

# 脚本里的路径都是相对 trainer/ 写的（../model 是 tokenizer），必须在 trainer/ 下运行。
cd "$REPO/third_party/minimind/trainer"

# lm_checkpoint 把续训用的 checkpoint 写死在 ../checkpoints，用软链接把它指到服务器的 checkpoint 目录。
ln -sfn "$CKPT/resume" ../checkpoints
# init_model 读 --from_weight 时用的是写死的 ../out，不看 --save_dir，同样用软链接指过去。
ln -sfn "$CKPT/out" ../out

nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv

python train_lora.py \
  --data_path "$DATA" \
  --save_dir "$CKPT/out" \
  --from_weight full_sft \
  --lora_name lora_medical \
  --max_seq_len 768 \
  --epochs 10 \
  --batch_size 32 \
  --learning_rate 1e-4 \
  --save_interval 2000 \
  "$@"
