"""项目级常量。

本地和云端用同一套代码，路径通过环境变量覆盖：

- ``AGENTIC_RL_MODEL``：模型 ID 或本地路径
- ``AGENTIC_RL_MODEL_DIR``：模型权重目录（云端指向数据盘）
- ``AGENTIC_RL_DATA_DIR``：数据集目录
- ``AGENTIC_RL_RESULTS_DIR``：评测结果、日志目录
"""

from __future__ import annotations

import os
from pathlib import Path

MODEL_ID = os.environ.get("AGENTIC_RL_MODEL", "Qwen/Qwen3-1.7B")

MODEL_DIR = Path(
    os.environ.get("AGENTIC_RL_MODEL_DIR", "checkpoints/models/Qwen3-1.7B")
)
DATA_DIR = Path(os.environ.get("AGENTIC_RL_DATA_DIR", "data"))
RESULTS_DIR = Path(os.environ.get("AGENTIC_RL_RESULTS_DIR", "results"))

# 评测和 rollout 共用一套采样参数，避免“训练时一个分布、评测时另一个分布”。
TEMPERATURE = 0.7
TOP_P = 0.8
TOP_K = 20
# 512 不够：用 Qwen3 的 tokenizer 实测，训练集 MATH 最长 prompt 627 token
# （GSM8K 最长 252）。640 覆盖全部训练样本，训练时不会被截断题面。
MAX_PROMPT_TOKENS = 640
MAX_RESPONSE_TOKENS = 1024

# 工具沙箱预算：Day 19 的 ReAct 和 Day 29 的 verl 工具共用同一套值。
# 评测和训练不一致，会让“工具失败”的分布和 reward 分布对不上，和采样参数一样要钉死。
SANDBOX_TIMEOUT_S = 5.0  # 单次工具调用的墙钟上限
SANDBOX_MEMORY_MB = 1024  # RLIMIT_AS，只在 Linux 生效（macOS 不支持，见 notes/day18.md）
# 工具输出会进上下文，所以这个数和 MAX_RESPONSE_TOKENS 是耦合的：
# 4 轮 × 约 300 token 的工具输出，要能塞进 rollout 的 max_model_len（Day 29 定 4096）。
MAX_TOOL_OUTPUT_CHARS = 1200

# 奖励权重：答对是主体，格式只做一点点 shaping。
# 格式分必须远小于 1.0，否则模型会学会“只写 \\boxed{}、不解题”（Day 34 的 reward hacking 观察项）。
REWARD_CORRECT_WEIGHT = 1.0
REWARD_FORMAT_WEIGHT = 0.1
# Day 34 奖励塑形消融：默认 0.0（主实验不给工具奖励），设 >0（如 0.2）观察是否出现 reward hacking。
REWARD_TOOL_WEIGHT = float(os.environ.get("AGENTIC_RL_TOOL_REWARD_WEIGHT", "0.0"))

# Qwen3 的混合思考模式。主实验关闭 thinking：
# 1) 和 Qwen2.5 风格的 CoT baseline 可比；
# 2) 1.7B 级模型的 thinking 很容易写满 1024 token；
# 3) 多轮工具调用时，每轮都 think 会让轨迹长度和显存不可控。
ENABLE_THINKING = False
