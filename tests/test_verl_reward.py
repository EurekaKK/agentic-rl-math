"""verl reward 适配层的单元测试（Day 23）。

四个问题：答对给多少、格式给多少、歧义怎么处理、数据集怎么路由。
"""

from __future__ import annotations

import pytest

from agentic_rl.config import REWARD_CORRECT_WEIGHT, REWARD_FORMAT_WEIGHT
from agentic_rl.rewards.verl_reward import compute_score


def test_correct_with_boxed():
    result = compute_score("openai/gsm8k", r"答案是 \boxed{18}", "18")
    assert result["acc"] == 1.0
    assert result["format"] == 1.0
    assert result["score"] == pytest.approx(REWARD_CORRECT_WEIGHT + REWARD_FORMAT_WEIGHT)


def test_correct_without_boxed_gets_no_format_score():
    # GSM8K 抽取器有“最后一行最后一个数字”的兜底，所以算对，但没有格式分
    result = compute_score("openai/gsm8k", "所以是 18", "18")
    assert result["acc"] == 1.0
    assert result["format"] == 0.0
    assert result["score"] == pytest.approx(REWARD_CORRECT_WEIGHT)


def test_wrong_with_boxed_gets_format_score_only():
    result = compute_score("openai/gsm8k", r"答案是 \boxed{24}", "18")
    assert result["acc"] == 0.0
    assert result["format"] == 1.0
    assert result["score"] == pytest.approx(REWARD_FORMAT_WEIGHT)


def test_empty_response_scores_zero():
    result = compute_score("openai/gsm8k", "", "18")
    assert result["score"] == 0.0
    assert result["format"] == 0.0


def test_ambiguous_answer_gets_nothing():
    """两个不同答案：判错，而且不给格式分——否则“多写几个答案”能被奖励。"""
    result = compute_score("openai/gsm8k", r"\boxed{18} 或者 \boxed{19}", "18")
    assert result["acc"] == 0.0
    assert result["format"] == 0.0
    assert result["ambiguous"] == 1.0
    assert result["score"] == 0.0


def test_math_expression_is_graded_symbolically():
    result = compute_score(
        "DigitalLearningGmbH/MATH-lighteval",
        r"因此 \boxed{\frac{1}{2}}",
        r"\frac{1}{2}",
    )
    assert result["acc"] == 1.0
    assert result["format"] == 1.0


def test_data_source_routes_to_math():
    """data_source 里带 math 就走 math 的抽取器（boxed 优先）。"""
    result = compute_score("DigitalLearningGmbH/MATH-lighteval", "答案 1/2", r"\frac{1}{2}")
    # math 抽取器先找 boxed，没有就退回最后一个数字 → "2"，判错
    assert result["acc"] == 0.0


def test_matches_verl_call_signature():
    """verl 的 NaiveRewardManager 用关键字参数调用（naive.py:130），参数名必须对得上。"""
    result = compute_score(
        data_source="openai/gsm8k",
        solution_str=r"答案是 \boxed{18}",
        ground_truth="18",
        extra_info={"index": 0},
    )
    assert result["score"] == pytest.approx(REWARD_CORRECT_WEIGHT + REWARD_FORMAT_WEIGHT)
