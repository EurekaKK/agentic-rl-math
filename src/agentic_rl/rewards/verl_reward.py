"""verl reward function 适配层（Day 23 实现）。

verl 的 reward function 签名是固定的一小段接口，数据里的 ``reward_model.ground_truth``
和 ``data_source`` 会传进来。这里只做适配，真正的判分逻辑在 :mod:`agentic_rl.rewards.answer`。

Day 23 还要决定：
- 纯推理 GRPO：reward = 答案正确（0/1）
- 带工具 GRPO：reward = 答案正确 + 很小的格式分 + 可选的工具调用奖励（Day 34 消融）
"""

from __future__ import annotations

import os
from typing import Any

from agentic_rl.agent.parse import extract_tool_outcomes
from agentic_rl.config import (
    REWARD_CORRECT_WEIGHT,
    REWARD_FORMAT_WEIGHT,
    REWARD_TOOL_WEIGHT,
)
from agentic_rl.rewards.answer import grade
from agentic_rl.rewards.format import format_reward


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict | None = None,
) -> dict[str, Any]:
    """verl 的 reward function 入口。

    签名固定成 verl ``NaiveRewardManager`` 调用它的方式（``naive.py:130``）：
    四个关键字参数，返回 float 或 dict。这里返回 dict：

    - ``score``：真正参与训练，``1.0 × 答对 + 0.1 × 格式对 + w_tool × 成功调工具``；
    - ``acc`` / ``format`` / ``tool_used``：写进 ``reward_extra_info``，
      方便在训练日志里分开观察准确率、格式率与工具调用率是否出现 reward hacking。

    判分复用 Day 16 的 :func:`agentic_rl.rewards.answer.grade`，和评测完全同一套，
    所以不会出现“训练判对、评测判错”的偏差。
    """
    dataset = "math" if "math" in (data_source or "").lower() else "gsm8k"
    result = grade(solution_str, ground_truth, dataset)
    # 多个不同答案算歧义：宁可判错，也不给格式分（否则“多写几个答案”能被奖励）
    fmt = 0.0 if result.ambiguous else format_reward(solution_str)
    outcomes = extract_tool_outcomes(solution_str)
    tool_used = 1.0 if any(outcomes) else 0.0
    # 每次调用时读环境变量，方便 Day 34 消融在启动脚本/单测里动态开关
    tool_weight = float(os.environ.get("AGENTIC_RL_TOOL_REWARD_WEIGHT", REWARD_TOOL_WEIGHT))
    return {
        "score": (
            REWARD_CORRECT_WEIGHT * float(result.correct)
            + REWARD_FORMAT_WEIGHT * fmt
            + tool_weight * tool_used
        ),
        "acc": float(result.correct),
        "format": fmt,
        "ambiguous": float(result.ambiguous),
        "tool_used": tool_used,
        "tool_calls_obs": float(len(outcomes)),
        "tool_successes": float(sum(outcomes)),
    }
