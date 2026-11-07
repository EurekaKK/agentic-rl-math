#!/usr/bin/env bash
# Day 27：LoRA SFT（baseline 3）。数据是 Day 26 的拒绝采样：GSM8K 3598 + MATH 2630 条。
#
#   bash configs/sft_lora_qwen3_1_7b.sh
#
# 和 GRPO 脚本同一套风格：路径、步数、rank 都能用环境变量覆盖。
set -xeuo pipefail

MODEL=${MODEL:-/root/data/models/Qwen3-1.7B}
TRAIN=${TRAIN:-/root/data/processed/sft_train.parquet}
VAL=${VAL:-/root/data/processed/sft_train_val.parquet}
OUT=${OUT:-/root/checkpoints/sft_lora}
EPOCHS=${EPOCHS:-2}
LORA_RANK=${LORA_RANK:-32}
LORA_ALPHA=${LORA_ALPHA:-64}
LR=${LR:-1e-4}
MICRO_BS=${MICRO_BS:-4}
GLOBAL_BS=${GLOBAL_BS:-32}
MAX_LEN=${MAX_LEN:-2048}
NGPU=${NGPU:-1}
TORCHRUN=${TORCHRUN:-/root/venv/bin/torchrun}

${TORCHRUN:-torchrun} --nnodes=1 --nproc_per_node="${NGPU}" -m verl.trainer.sft_trainer \
  data.train_files="${TRAIN}" \
  data.val_files="${VAL}" \
  data.messages_key=messages \
  data.max_length="${MAX_LEN}" \
  data.truncation=error \
  data.micro_batch_size_per_gpu="${MICRO_BS}" \
  data.train_batch_size="${GLOBAL_BS}" \
  data.use_dynamic_bsz=true \
  data.num_workers=2 \
  data.ignore_input_ids_mismatch=true \
  model.path="${MODEL}" \
  model.use_remove_padding=true \
  +model.override_config.attn_implementation=sdpa \
  model.lora_rank="${LORA_RANK}" \
  model.lora_alpha="${LORA_ALPHA}" \
  engine=fsdp \
  optim.lr="${LR}" \
  optim.lr_warmup_steps_ratio=0.03 \
  trainer.total_epochs="${EPOCHS}" \
  trainer.default_local_dir="${OUT}" \
  trainer.project_name=agentic-rl \
  trainer.experiment_name=sft_lora_qwen3_1.7b \
  trainer.logger='["console"]' \
  trainer.save_freq=-1 \
  trainer.max_ckpt_to_keep=1 \
  trainer.resume_mode=disable \
  trainer.n_gpus_per_node="${NGPU}" \
  trainer.nnodes=1
