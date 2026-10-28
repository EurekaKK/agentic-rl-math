"""格式奖励（Day 23 实现）。

除了“答案对不对”，GRPO 还可以给格式一个很小的奖励，帮助模型尽早学会：

- 最终答案放在 ``\\boxed{}`` 里；
- 有可见的解题步骤，而不是只输出一个数字；
- 没有明显的重复、乱码、角色错乱。

注意：格式奖励的总权重必须远小于答案奖励，否则模型会学会“只写格式、不解题”，
这就是 Day 34 要观察的 reward hacking。
"""

from __future__ import annotations


def format_reward(response: str) -> float:
    """返回 0.0–1.0 之间的格式分。Day 23 设计具体规则和权重。"""
    raise NotImplementedError("Day 23：实现 format_reward")
