"""Day 21：GRPO 的组内 advantage 和 KL 项（练习，留了四个空）。

对应 DeepSeekMath（arXiv:2402.03300）4.1 节：

- 公式 (3)：GRPO 目标，组内归一化的 advantage + 直接进 loss 的 KL；
- 公式 (4)：k3 KL 估计量；
- 4.1.2：outcome supervision 下 ``Â_{i,t} = (r_i - mean(r)) / std(r)``，整条输出共享一个值。

实现完之后跑：

    .venv/bin/python -m pytest tests/test_grpo_math.py -v
    .venv/bin/python learn/day21_grpo/grpo_math.py
"""

from __future__ import annotations

import math
from collections.abc import Sequence
import statistics


def group_advantage(rewards: Sequence[float]) -> list[float]:
    """把同一道题采样的 G 条 reward 归一化成 advantage（公式在 4.1.2）。

    要求：均值归一化到 0、标准差归一化到 1（用总体标准差，ddof=0）；
    全组 reward 相同时返回全 0（不能除以 0，这种组也不产生梯度）。
    """
    mean = sum(rewards) / len(rewards)
    std = statistics.pstdev(rewards)
    if std < 1e-12:  # 全对/全错：标准差的浮点误差可能不是 0，但除法会炸
        return [0.0] * len(rewards)
    return [(reward - mean) / std for reward in rewards]


def k1_kl(logp: float, logp_ref: float) -> float:
    """k1 估计量：``log(π_θ/π_ref)``。

    无偏，但单个样本可以为负——所以不能直接当“KL 惩罚”逐 token 累加。
    """
    return logp - logp_ref


def k3_kl(logp: float, logp_ref: float) -> float:
    """k3 估计量（论文公式 4），输入是两个模型对同一个 token 的 log 概率。

    提示：先算 ratio = π_ref/π_θ = exp(logp_ref − logp)，再写成 r − log r − 1。
    """
    return math.exp(logp_ref - logp) - (logp_ref - logp) - 1


def token_advantages(rewards: Sequence[float], lengths: Sequence[int]) -> list[list[float]]:
    """把每条输出的 outcome advantage 广播到它的每个 token（outcome supervision）。

    这是 Day 23 接 verl 时的关键：一条回答的所有 token 用同一个 advantage，
    但工具返回的 token 不能算 loss（loss mask），两者别混。
    """
    adv = group_advantage(rewards)        # 复用上面那个，不要重写一遍
    ans = []
    for i, length in enumerate(lengths):
        ans.append([adv[i]] * length)
    return ans


def _demo() -> None:
    """实现完上面的函数后，跑这个看数字对不对。"""
    rewards = [1.0, 0.0, 1.0, 0.0]
    print("rewards      :", rewards)
    print("advantages   :", [round(value, 4) for value in group_advantage(rewards)])
    print("token 级     :", token_advantages(rewards, [2, 3, 1, 2]))

    print("\nKL 估计量（同样的两个 logprob）")
    for logp_ref in (0.0, -0.5, -1.0, 0.5):
        print(
            f"  logp_ref={logp_ref:+.1f}  k1={k1_kl(0.0, logp_ref):+.4f}  "
            f"k3={k3_kl(0.0, logp_ref):.4f}"
        )

    print("\n只减均值、不除 std：", [r - sum(rewards) / len(rewards) for r in rewards])


if __name__ == "__main__":
    _demo()
