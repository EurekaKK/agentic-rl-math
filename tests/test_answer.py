"""答案判分的单元测试。

Day 16 实现 ``rewards/answer.py`` 后，把模块级的 ``pytestmark`` 删掉。
现在用 skip 标记，避免 Day 15 的骨架一跑 pytest 就红一片。
"""

import pytest

from agentic_rl.rewards.answer import (
    equivalent,
    extract_gsm8k_answer,
    extract_last_boxed,
    grade,
)

pytestmark = pytest.mark.skip(reason="Day 16：实现 rewards/answer.py 后删除这一行")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (r"so \boxed{42}", "42"),
        (r"so \boxed { 42 }", "42"),
        (r"\boxed{\frac{1}{2}}", r"\frac{1}{2}"),
        (r"\boxed{1} and \boxed{2}", "2"),
        ("no box here", None),
        (r"\boxed{1", None),
    ],
)
def test_extract_last_boxed(text, expected):
    assert extract_last_boxed(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("#### 18", "18"),
        ("The answer is 1,000\n#### 1,000", "1,000"),
        (r"so \boxed{7}", "7"),
        ("no answer", None),
    ],
)
def test_extract_gsm8k_answer(text, expected):
    assert extract_gsm8k_answer(text) == expected


@pytest.mark.parametrize(
    ("pred", "gold"),
    [
        ("18", "18"),
        ("18.0", "18"),
        ("$18", "18"),
        ("1/2", "0.5"),
        (r"\frac{1}{2}", "0.5"),
        (r"\sqrt{2}", r"2^{1/2}"),
        ("x^2 + 2x + 1", "(x+1)^2"),
    ],
)
def test_equivalent(pred, gold):
    assert equivalent(pred, gold)


@pytest.mark.parametrize(
    ("pred", "gold"),
    [
        ("17", "18"),
        ("1/3", "0.5"),
        (r"\sqrt{2}", "1.414"),
    ],
)
def test_not_equivalent(pred, gold):
    assert not equivalent(pred, gold)


def test_grade_without_answer():
    result = grade("I don't know", "18", dataset="gsm8k")
    assert not result.correct
    assert result.pred.kind == "none"
