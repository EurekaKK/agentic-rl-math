#!/usr/bin/env bash
# Day 31+：带 Python 工具的 GRPO（主方法）。
#
#   MODEL=/root/data/models/Qwen3-1.7B DATA_DIR=/root/data/processed \
#     STEPS=300 bash configs/grpo_tool_qwen3_1_7b.sh
#
# 和纯推理版（grpo_reasoning_qwen3_1_7b.sh）的差别只有「多轮 + 工具」这几行：
#   rollout.multi_turn.enable / tool_config_path / agent.default_agent_loop
# 以及更长的 response_length（工具返回的 token 也算在 response 里）。
set -xeuo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)

MODEL=${MODEL:-/root/data/models/Qwen3-1.7B}
DATA_DIR=${DATA_DIR:-/root/data/processed}
OUT_DIR=${OUT_DIR:-/root/checkpoints/grpo_tool}
STEPS=${STEPS:-300}
SEED=${SEED:-1}
NGPU=${NGPU:-1}
TP=${TP:-1}
TRAIN_BS=${TRAIN_BS:-32}
MINI_BS=${MINI_BS:-16}
MICRO_BS=${MICRO_BS:-1}
DL_WORKERS=${DL_WORKERS:-0}
LR=${LR:-1e-6}
KL_COEF=${KL_COEF:-0.01}
ENTROPY_COEFF=${ENTROPY_COEFF:-0.0}
TOOL_REWARD_WEIGHT=${TOOL_REWARD_WEIGHT:-0.0}
SELECTIVE_REWARD_WEIGHT=${SELECTIVE_REWARD_WEIGHT:-0.0}
# E8（2026-11-26）：不该调却调了的惩罚比例。0.25 = 旧口径（w/4），1.0 = 对称惩罚。
SELECTIVE_PENALTY_RATIO=${SELECTIVE_PENALTY_RATIO:-0.25}
# E-cost（2026-12-02）：每次工具调用扣 CALL_COST（与家族无关）。0 = 关闭
CALL_COST=${CALL_COST:-0.0}
REWARD_DEBUG=${REWARD_DEBUG:-0}
TEMPERATURE=${TEMPERATURE:-0.7}
TOP_P=${TOP_P:-0.8}
ROLLOUT_GPU_MEM=${ROLLOUT_GPU_MEM:-0.35}
TOOL_CONFIG=${TOOL_CONFIG:-${REPO_ROOT}/configs/tools/python_tool.yaml}
# 设了 DUMP_DIR 就把每步 rollout 的文本 dump 下来（冒烟用；正式训练别开，几百 MB）
DUMP_DIR=${DUMP_DIR:-}
# 训练集可按需覆盖（混 musttool 时指向 mix_train_tool.parquet）
TRAIN_FILES=${TRAIN_FILES:-}
# MASK_DEBUG=1 时换成会打印 [mask-debug] 的 agent loop（configs/tools/agent_loop_debug.yaml）
if [ "${MASK_DEBUG:-0}" = "1" ]; then
  AGENT_LOOP=${AGENT_LOOP:-tool_agent_debug}
else
  AGENT_LOOP=${AGENT_LOOP:-tool_agent}
fi
AGENT_LOOP_CONFIG=${AGENT_LOOP_CONFIG:-${REPO_ROOT}/configs/tools/agent_loop_debug.yaml}
MAX_ASSISTANT_TURNS=${MAX_ASSISTANT_TURNS:-4}
MAX_USER_TURNS=${MAX_USER_TURNS:-4}
MAX_TOOL_RESPONSE_TOKENS=${MAX_TOOL_RESPONSE_TOKENS:-400}
# 2048 不够：Day 31 实测 19/128 条撞满上限、p90 已 2822 字符（notes/day31.md §7）
MAX_RESPONSE=${MAX_RESPONSE:-3072}
# prompt 1024 + response 3072 + 余量；vLLM 按这个值预留 KV cache
MAX_MODEL_LEN=${MAX_MODEL_LEN:-4352}
SAVE_FREQ=${SAVE_FREQ:-50}
GRAD_CKPT=${GRAD_CKPT:-true}
FSDP_STRATEGY=${FSDP_STRATEGY:-fsdp}
ACTOR_MODEL_DTYPE=${ACTOR_MODEL_DTYPE:-fp32}
REF_MODEL_DTYPE=${REF_MODEL_DTYPE:-bfloat16}
REF_OFFLOAD=${REF_OFFLOAD:-false}
ACTOR_OFFLOAD=${ACTOR_OFFLOAD:-false}
OFFLOAD_POLICY=${OFFLOAD_POLICY:-false}
PPO_MAX_TOKEN_LEN=${PPO_MAX_TOKEN_LEN:-16384}

# 工具类要能被 import（class_name 是完整模块路径）
export PYTHONPATH="${PYTHONPATH:+${PYTHONPATH}:}${REPO_ROOT}/src"
export AGENTIC_RL_TOOL_REWARD_WEIGHT="${TOOL_REWARD_WEIGHT}"
export AGENTIC_RL_SELECTIVE_REWARD_WEIGHT="${SELECTIVE_REWARD_WEIGHT}"
export AGENTIC_RL_SELECTIVE_PENALTY_RATIO="${SELECTIVE_PENALTY_RATIO}"
export AGENTIC_RL_CALL_COST="${CALL_COST}"
export AGENTIC_RL_REWARD_DEBUG="${REWARD_DEBUG}"
export TOKENIZERS_PARALLELISM=true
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
# 31GB 内存的机器上 Ray 的 OOM killer 会在 worker 加载模型时误杀 actor（2026-11-15 实测
# OutOfMemoryError），关掉监控阈值让它别杀；object_store 默认吃 30% 内存，也压到 2GB。
export RAY_memory_monitor_refresh_ms=${RAY_memory_monitor_refresh_ms:-0}
# Ray 默认给每个 actor 设 CUDA_VISIBLE_DEVICES=<它分到的那张卡>，actor 里只有 device 0；
# 但 verl 的 FSDP engine 用组内 local_rank 去 set_device(1) → "invalid device ordinal"
# （2026-11-15 在 2×5090 上实测）。让 Ray 不要改这个变量，actor 就能看到全部卡、
# local_rank 直接对物理卡号。
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
# transformers 5.x 默认开启 hub kernels，国内 hf-mirror 验签失败或卸载 kernels 后会报 ValueError
export USE_HUB_KERNELS=${USE_HUB_KERNELS:-0}
VERL_DIST_BACKEND=${VERL_DIST_BACKEND:-}

# 多卡要用 torchrun 起（FSDP 分片靠 RANK/WORLD_SIZE）；单卡直接 python -m。
if [ "${NGPU}" -gt 1 ]; then
  LAUNCH=("${TORCHRUN:-torchrun}" --nnodes=1 --nproc_per_node="${NGPU}" -m verl.trainer.main_ppo)
else
  LAUNCH=("${PYTHON:-python3}" -m verl.trainer.main_ppo)
fi

# 注意：下面这个参数列表里**不能放注释行**。`\` 续行后接 `#` 会把后面整条逻辑行吃掉，
# 参数从那里被截断（verl 掉回默认 n_gpus_per_node=8，报 "desired GPUs 8"）。
# max_model_len=4096：Qwen3 默认 max_position=40960，vLLM 会按它预留 KV，
# 我们最长 1024+2048，不设的话小显存机器直接 "KV cache is needed 4.38GiB > available"。
"${LAUNCH[@]}" \
  '++ray_kwargs.ray_init.runtime_env.env_vars.TORCHELASTIC_USE_AGENT_STORE="False"' \
  "++ray_kwargs.ray_init.runtime_env.env_vars.AGENTIC_RL_TOOL_REWARD_WEIGHT=\"${TOOL_REWARD_WEIGHT}\"" \
  "++ray_kwargs.ray_init.runtime_env.env_vars.AGENTIC_RL_SELECTIVE_REWARD_WEIGHT=\"${SELECTIVE_REWARD_WEIGHT}\"" \
  "++ray_kwargs.ray_init.runtime_env.env_vars.AGENTIC_RL_SELECTIVE_PENALTY_RATIO=\"${SELECTIVE_PENALTY_RATIO}\"" \
  "++ray_kwargs.ray_init.runtime_env.env_vars.AGENTIC_RL_CALL_COST=\"${CALL_COST}\"" \
  "++ray_kwargs.ray_init.runtime_env.env_vars.AGENTIC_RL_REWARD_DEBUG=\"${REWARD_DEBUG}\"" \
  "++ray_kwargs.ray_init.runtime_env.env_vars.USE_HUB_KERNELS=\"${USE_HUB_KERNELS}\"" \
  ${VERL_DIST_BACKEND:+"++ray_kwargs.ray_init.runtime_env.env_vars.VERL_DIST_BACKEND=\"${VERL_DIST_BACKEND}\""} \
  ++ray_kwargs.ray_init.object_store_memory=2000000000 \
  algorithm.adv_estimator=grpo \
  algorithm.norm_adv_by_std_in_grpo=true \
  algorithm.use_kl_in_reward=false \
  algorithm.kl_ctrl.kl_coef=0.001 \
  data.train_files="${TRAIN_FILES:-[${DATA_DIR}/gsm8k_train_tool.parquet,${DATA_DIR}/math_train_tool.parquet]}" \
  data.val_files="[${DATA_DIR}/gsm8k_train_tool.parquet]" \
  data.train_batch_size="${TRAIN_BS}" \
  data.val_batch_size=8 \
  data.max_prompt_length=1024 \
  data.max_response_length="${MAX_RESPONSE}" \
  data.filter_overlong_prompts=true \
  data.truncation=error \
  data.seed="${SEED}" \
  data.dataloader_num_workers="${DL_WORKERS}" \
  +data.apply_chat_template_kwargs.enable_thinking=false \
  actor_rollout_ref.model.path="${MODEL}" \
  actor_rollout_ref.model.use_remove_padding=true \
  actor_rollout_ref.model.enable_gradient_checkpointing="${GRAD_CKPT}" \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.actor.strategy="${FSDP_STRATEGY}" \
  actor_rollout_ref.ref.strategy="${FSDP_STRATEGY}" \
  actor_rollout_ref.actor.fsdp_config.model_dtype="${ACTOR_MODEL_DTYPE}" \
  actor_rollout_ref.ref.fsdp_config.model_dtype="${REF_MODEL_DTYPE}" \
  actor_rollout_ref.actor.fsdp_config.param_offload="${ACTOR_OFFLOAD}" \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload="${ACTOR_OFFLOAD}" \
  actor_rollout_ref.actor.fsdp_config.offload_policy="${OFFLOAD_POLICY}" \
  actor_rollout_ref.ref.fsdp_config.param_offload="${REF_OFFLOAD}" \
  actor_rollout_ref.actor.optim.lr="${LR}" \
  actor_rollout_ref.actor.ppo_mini_batch_size="${MINI_BS}" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${MICRO_BS}" \
  actor_rollout_ref.actor.use_kl_loss=true \
  actor_rollout_ref.actor.kl_loss_coef="${KL_COEF}" \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.loss_agg_mode=token-mean \
  actor_rollout_ref.actor.entropy_coeff="${ENTROPY_COEFF}" \
  actor_rollout_ref.actor.use_dynamic_bsz=true \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN}" \
  actor_rollout_ref.actor.use_torch_compile=false \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.temperature="${TEMPERATURE}" \
  actor_rollout_ref.rollout.top_p="${TOP_P}" \
  actor_rollout_ref.rollout.tensor_model_parallel_size="${TP}" \
  actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEM}" \
  actor_rollout_ref.rollout.max_model_len="${MAX_MODEL_LEN}" \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=16384 \
  actor_rollout_ref.rollout.multi_turn.enable=true \
  actor_rollout_ref.rollout.multi_turn.format=hermes \
  actor_rollout_ref.rollout.multi_turn.tool_config_path="${TOOL_CONFIG}" \
  actor_rollout_ref.rollout.multi_turn.max_assistant_turns="${MAX_ASSISTANT_TURNS}" \
  actor_rollout_ref.rollout.multi_turn.max_user_turns="${MAX_USER_TURNS}" \
  actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
  actor_rollout_ref.rollout.multi_turn.max_tool_response_length="${MAX_TOOL_RESPONSE_TOKENS}" \
  actor_rollout_ref.rollout.multi_turn.tool_response_truncate_side=middle \
  actor_rollout_ref.rollout.agent.default_agent_loop="${AGENT_LOOP}" \
  actor_rollout_ref.rollout.agent.agent_loop_config_path="${AGENT_LOOP_CONFIG}" \
  custom_reward_function.path="${REPO_ROOT}/src/agentic_rl/rewards/verl_reward.py" \
  custom_reward_function.name=compute_score \
  ++reward.custom_reward_function.path="${REPO_ROOT}/src/agentic_rl/rewards/verl_reward.py" \
  ++reward.custom_reward_function.name=compute_score \
  trainer.total_epochs=1 \
  ${DUMP_DIR:+trainer.rollout_data_dir="${DUMP_DIR}"} \
  trainer.total_training_steps="${STEPS}" \
  trainer.n_gpus_per_node="${NGPU}" \
  trainer.nnodes=1 \
  trainer.project_name=agentic-rl \
  trainer.experiment_name=grpo_tool_qwen3_1.7b \
  trainer.default_local_dir="${OUT_DIR}" \
  trainer.save_freq="${SAVE_FREQ}" \
  trainer.max_actor_ckpt_to_keep=2 \
  trainer.resume_mode=auto \
  trainer.test_freq=-1 \
  trainer.val_before_train=false \
  trainer.logger='["console"]'
