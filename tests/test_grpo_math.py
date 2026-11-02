"""Day 21 练习的属性测试：实现 ``learn/day21_grpo/grpo_math.py`` 后删掉 skip。

这些测试不检查具体实现，只检查数学性质：
- 组内 advantage 均值 0、标准差 1，全相同的组返回 0；
- k3 恒非负、相等时为 0、小偏差时约等于 x²/2；
- k1 单样本可以为负（所以不能当逐 token 惩罚）；
- outcome advantage 广播到每条输出的每个 token。
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "learn" / "day21_grpo"))

from grpo_math import group_advantage, k1_kl, k3_kl, token_advantages  # noqa: E402


def test_group_advantage_has_zero_mean_and_unit_std():
    advantages = group_advantage([1.0, 2.0, 3.0, 4.0])
    assert sum(advantages) / len(advantages) == pytest.approx(0.0, abs=1e-9)
    mean = sum(advantages) / len(advantages)
    std = math.sqrt(sum((a - mean) ** 2 for a in advantages) / len(advantages))
    assert std == pytest.approx(1.0, abs=1e-9)


def test_group_advantage_is_zero_when_all_rewards_equal():
    assert group_advantage([1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0]
    assert group_advantage([0.7]) == [0.0]


def test_k3_is_zero_at_equality_and_positive_otherwise():
    assert k3_kl(-0.5, -0.5) == pytest.approx(0.0, abs=1e-12)
    assert k3_kl(0.0, -0.5) > 0
    assert k3_kl(0.0, 0.5) > 0


def test_k3_matches_quadratic_approximation_for_small_gap():
    for gap in (1e-3, 1e-2):
        assert k3_kl(0.0, -gap) == pytest.approx(gap**2 / 2, rel=1e-2)


def test_k1_can_be_negative():
    # π_θ 比 π_ref 小的时候，k1 = log(π_θ/π_ref) < 0
    assert k1_kl(-1.0, 0.0) < 0
    assert k1_kl(0.0, 0.0) == pytest.approx(0.0, abs=1e-12)


def test_token_advantages_broadcast_outcome_reward():
    advantages = token_advantages([1.0, 0.0], [2, 3])
    assert len(advantages) == 2
    assert advantages[0] == pytest.approx([1.0, 1.0])
    assert advantages[1] == pytest.approx([-1.0, -1.0, -1.0])
