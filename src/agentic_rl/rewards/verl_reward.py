"""verl reward function 适配层（Day 23 实现）。

verl 的 reward function 签名是固定的一小段接口，数据里的 ``reward_model.ground_truth``
和 ``data_source`` 会传进来。这里只做适配，真正的判分逻辑在 :mod:`agentic_rl.rewards.answer`。

Day 23 还要决定：
- 纯推理 GRPO：reward = 答案正确（0/1）
- 带工具 GRPO：reward = 答案正确 + 很小的格式分 + 可选的工具调用奖励（Day 34 消融）
"""

from __future__ import annotations

from typing import Any

from agentic_rl.config import REWARD_CORRECT_WEIGHT, REWARD_FORMAT_WEIGHT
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

    - ``score``：真正参与训练，``1.0 × 答对 + 0.1 × 格式对``；
    - ``acc`` / ``format``：naive manager 会把它们写进 ``reward_extra_info``，
      训练日志里能分开看准确率和格式率——调格式权重时有数据可依。

    判分复用 Day 16 的 :func:`agentic_rl.rewards.answer.grade`，和评测完全同一套，
    所以不会出现“训练判对、评测判错”的偏差。
    """
    dataset = "math" if "math" in (data_source or "").lower() else "gsm8k"
    result = grade(solution_str, ground_truth, dataset)
    # 多个不同答案算歧义：宁可判错，也不给格式分（否则“多写几个答案”能被奖励）
    fmt = 0.0 if result.ambiguous else format_reward(solution_str)
    return {
        "score": REWARD_CORRECT_WEIGHT * float(result.correct) + REWARD_FORMAT_WEIGHT * fmt,
        "acc": float(result.correct),
        "format": fmt,
        "ambiguous": float(result.ambiguous),
    }
