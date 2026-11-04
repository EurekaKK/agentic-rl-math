"""格式奖励（Day 23 实现）。

除了“答案对不对”，GRPO 还可以给格式一个很小的奖励，帮助模型尽早学会：

- 最终答案放在 ``\\boxed{}`` 里；
- 有可见的解题步骤，而不是只输出一个数字；
- 没有明显的重复、乱码、角色错乱。

注意：格式奖励的总权重必须远小于答案奖励，否则模型会学会“只写格式、不解题”，
这就是 Day 34 要观察的 reward hacking。
"""

from __future__ import annotations

from agentic_rl.rewards.answer import extract_last_boxed


def format_reward(response: str) -> float:
    """返回 0.0 / 1.0：最终答案有没有用合法的 ``\\boxed{...}`` 写出来。

    只判一件事，而且用**和判分同一个解析器**（``extract_last_boxed``，花括号配平、
    内容非空），避免“训练觉得格式对、评测觉得错”。

    为什么不做更细的规则（步骤、长度、重复检测）：

    - 规则越细越容易被优化：给“有步骤”加分，模型就写废话；给“不太短”加分，就拉长；
    - 格式分的目的是在难题组里造区分度（全错组 advantage 全 0），不是教写作；
    - 权重在 ``config.REWARD_FORMAT_WEIGHT``（0.1），远小于答对的 1.0。
    """
    return 1.0 if extract_last_boxed(response) is not None else 0.0
