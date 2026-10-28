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
MAX_PROMPT_TOKENS = 512
MAX_RESPONSE_TOKENS = 1024

# Qwen3 的混合思考模式。主实验关闭 thinking：
# 1) 和 Qwen2.5 风格的 CoT baseline 可比；
# 2) 1.7B 级模型的 thinking 很容易写满 1024 token；
# 3) 多轮工具调用时，每轮都 think 会让轨迹长度和显存不可控。
ENABLE_THINKING = False
