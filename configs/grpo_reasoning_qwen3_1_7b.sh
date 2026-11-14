#!/usr/bin/env bash
# Day 24：纯推理 GRPO（baseline 2），Qwen3-1.7B，2×48G。
#
#   冒烟（先跑这个）：STEPS=20 bash configs/grpo_reasoning_qwen3_1_7b.sh
#   正式：           STEPS=300 bash configs/grpo_reasoning_qwen3_1_7b.sh
#
# 所有路径都能用环境变量覆盖，仓库里不写死云上路径：
#   MODEL  DATA_DIR  OUT_DIR  STEPS  SEED  NGPU
#
# 超参的来源（都在 notes/ 里）：
#   - 组大小 n=8、KL 进 loss（算法）：notes/day21.md、day22.md
#   - 长度 640/1024/2048（实测覆盖全部训练 prompt）：notes/day23.md
#   - reward = 1.0×答对 + 0.1×格式：notes/day23.md
#   - 总步数按预算倒推，冒烟后填：README 的预算表
set -xeuo pipefail

MODEL=${MODEL:-/root/data/models/Qwen3-1.7B}
DATA_DIR=${DATA_DIR:-/root/data/processed}
OUT_DIR=${OUT_DIR:-/root/checkpoints/grpo_reasoning}
STEPS=${STEPS:-20}
SEED=${SEED:-1}
NGPU=${NGPU:-1}
TRAIN_BS=${TRAIN_BS:-32}    # 显存/内存吃紧时降到 32
MINI_BS=${MINI_BS:-16}
MICRO_BS=${MICRO_BS:-1}
PROJECT=${PROJECT:-agentic-rl}
EXPERIMENT=${EXPERIMENT:-grpo_reasoning_qwen3_1.7b}

# 有些 VM 上 torch 2.11 的 libuv TCPStore 会在 rendezvous 阶段挂死（2026-11-15 在 2×5090
# 上：4 个 worker 卡在 init_process_group 十分钟，MASTER_PORT 一直没人 listen）。
# 关掉 libuv、回退到普通 socket 实现即可；单卡也设，避免下次换机器再踩。
export USE_LIBUV=${USE_LIBUV:-0}
# torchrun 会把 TORCHELASTIC_USE_AGENT_STORE=True 传给子进程，这个变量又被 Ray worker
# 继承；于是 verl 在 Ray 里调 init_process_group 时，torch 以为要连 elastic agent 的
# TCPStore（is_master=False），而那个服务只存在于 torchrun 自己的 agent 上，按 verl 给的
# MASTER_PORT 根本没人监听 → 4 个 worker 全部卡死在 _create_c10d_store（2026-11-15 实测）。
# 置 False 让它走「rank 0 自己当 master」的经典路径。
export TORCHELASTIC_USE_AGENT_STORE=False
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export PYTHONUNBUFFERED=1
# 多卡 FSDP/TP 走 PCIe（4090 无 NVLink），关掉 P2P 更稳
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}

${PYTHON:-python3} -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.norm_adv_by_std_in_grpo=true \
  algorithm.use_kl_in_reward=false \
  algorithm.kl_ctrl.kl_coef=0.001 \
  data.train_files="[${DATA_DIR}/gsm8k_train.parquet,${DATA_DIR}/math_train.parquet]" \
  data.val_files="[${DATA_DIR}/gsm8k_train.parquet]" \
  data.train_batch_size=${TRAIN_BS} \
  data.val_batch_size=16 \
  data.max_prompt_length=640 \
  data.max_response_length=1024 \
  data.filter_overlong_prompts=true \
  data.truncation=error \
  data.seed="${SEED}" \
  data.dataloader_num_workers=${DL_WORKERS:-0} \
  +data.apply_chat_template_kwargs.enable_thinking=false \
  actor_rollout_ref.model.path="${MODEL}" \
  actor_rollout_ref.model.use_remove_padding=true \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.actor.optim.lr=${LR:-1e-6} \
  actor_rollout_ref.actor.ppo_mini_batch_size=${MINI_BS} \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${MICRO_BS} \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=16384 \
  actor_rollout_ref.actor.use_kl_loss=true \
  actor_rollout_ref.actor.kl_loss_coef=${KL_COEF:-0.001} \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.loss_agg_mode=token-mean \
  actor_rollout_ref.actor.entropy_coeff=0.0 \
  actor_rollout_ref.actor.use_dynamic_bsz=true \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384 \
  actor_rollout_ref.actor.use_torch_compile=false \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.temperature=${TEMPERATURE:-0.7} \
  actor_rollout_ref.rollout.top_p=${TOP_P:-0.8} \
  actor_rollout_ref.rollout.tensor_model_parallel_size=${TP:-1} \
  actor_rollout_ref.rollout.max_model_len=2048 \
  actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM:-0.4} \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
  custom_reward_function.path="${PWD}/src/agentic_rl/rewards/verl_reward.py" \
  custom_reward_function.name=compute_score \
  trainer.total_epochs=1 \
  trainer.total_training_steps="${STEPS}" \
  trainer.n_gpus_per_node="${NGPU}" \
  trainer.nnodes=1 \
  trainer.project_name="${PROJECT}" \
  trainer.experiment_name="${EXPERIMENT}" \
  trainer.default_local_dir="${OUT_DIR}" \
  trainer.save_freq=50 \
  trainer.max_actor_ckpt_to_keep=2 \
  trainer.resume_mode=auto \
  trainer.test_freq=-1 \
  trainer.val_before_train=false \
  trainer.logger='["console"]'
