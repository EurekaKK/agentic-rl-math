"""verl reward function 适配层（Day 23 实现）。

verl 的 reward function 签名是固定的一小段接口，数据里的 ``reward_model.ground_truth``
和 ``data_source`` 会传进来。这里只做适配，真正的判分逻辑在 :mod:`agentic_rl.rewards.answer`。

Day 23 还要决定：
- 纯推理 GRPO：reward = 答案正确（0/1）
- 带工具 GRPO：reward = 答案正确 + 很小的格式分 + 可选的工具调用奖励（Day 34 消融）
"""

from __future__ import annotations


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict | None = None,
) -> float:
    """verl 的 reward function 入口。Day 23 接 answer.grade + format.format_reward。"""
    raise NotImplementedError("Day 23：实现 compute_score")
