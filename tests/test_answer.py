"""答案判分的单元测试。"""

import pytest

from agentic_rl.rewards.answer import (
    equivalent,
    extract_gsm8k_answer,
    extract_last_boxed,
    grade,
    normalize_answer,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (r"so \boxed{42}", "42"),
        (r"so \boxed { 42 }", "42"),
        (r"\boxed{\frac{1}{2}}", r"\frac{1}{2}"),
        (r"\boxed{1} and \boxed{2}", "2"),
        ("no box here", None),
        (r"\boxed{1", None),
        (r"\boxed{}", None),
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
        ("The answer is 18 apples", "18"),
        ("no answer", None),
    ],
)
def test_extract_gsm8k_answer(text, expected):
    assert extract_gsm8k_answer(text) == expected


def test_normalize_kind():
    assert normalize_answer(r"\frac{1}{2}").kind == "number"
    assert normalize_answer("x + 1").kind == "expression"
    assert normalize_answer(None).kind == "none"
    assert normalize_answer(r"\boxed{}").kind == "none"


@pytest.mark.parametrize(
    ("pred", "gold"),
    [
        ("18", "18"),
        ("18.0", "18"),
        ("$18", "18"),
        ("1/2", "0.5"),
        (r"\frac{1}{2}", "0.5"),
        (r"\frac12", "0.5"),
        (r"\sqrt2", r"\sqrt{2}"),
        (r"x = 3", "3"),
        (r"\sqrt{2}", r"2^{1/2}"),
        ("x^2 + 2x + 1", "(x+1)^2"),
        ("1,000", "1000"),
        ("18 apples", "18"),
        ("(-3)", "-3"),
        (r"50\%", "0.5"),
        ("2x + 2", "2(x + 1)"),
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
        ("2x", "2"),
        ("5y", "5"),
    ],
)
def test_not_equivalent(pred, gold):
    assert not equivalent(pred, gold)


def test_grade_without_answer():
    result = grade("I don't know", "18", dataset="gsm8k")
    assert not result.correct
    assert result.pred.kind == "none"


def test_grade_gsm8k_fallback():
    result = grade("The answer is 18 apples", "18", dataset="gsm8k")
    assert result.correct


def test_grade_math_boxed_fraction():
    result = grade(r"so the answer is \boxed{\frac{1}{2}}", "0.5", dataset="math")
    assert result.correct
    assert result.pred.kind == "number"


def test_grade_multiple_distinct_boxes_is_ambiguous():
    result = grade(r"maybe \boxed{5} or \boxed{6}", "6", dataset="math")
    assert not result.correct
    assert result.ambiguous


def test_grade_repeated_same_box_is_not_ambiguous():
    result = grade(r"\boxed{6} ... final \boxed{6}", "6", dataset="math")
    assert result.correct
    assert not result.ambiguous


def test_tuple_like_answer_does_not_crash():
    """parse_expr("1, 2") 返回 Tuple 而不是 Expr，不能让它崩（Day 24 踩到）。"""
    from agentic_rl.rewards.answer import equivalent, normalize_answer

    assert normalize_answer("1, 2").kind == "expression"
    assert equivalent("1, 2", "3") is False
    assert equivalent("(1, 2)", "(1, 2)") is True
