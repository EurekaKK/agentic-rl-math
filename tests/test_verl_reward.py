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


def test_tool_reward_ablation_off_by_default(monkeypatch):
    monkeypatch.delenv("AGENTIC_RL_TOOL_REWARD_WEIGHT", raising=False)
    sol = (
        '<tool_call>{"name": "python", "arguments": {"code": "print(18)"}}</tool_call>\n'
        "<observation>\npython exit_code=0 duration=0.02s\nstdout:\n18\nstderr:\n(empty)\n</observation>\n"
        r"答案是 \boxed{18}"
    )
    result = compute_score("openai/gsm8k", sol, "18")
    assert result["tool_used"] == 1.0
    assert result["tool_calls_obs"] == 1.0
    assert result["tool_successes"] == 1.0
    assert result["score"] == pytest.approx(REWARD_CORRECT_WEIGHT + REWARD_FORMAT_WEIGHT)


def test_tool_reward_ablation_adds_bonus_only_on_real_success(monkeypatch):
    monkeypatch.setenv("AGENTIC_RL_TOOL_REWARD_WEIGHT", "0.2")
    ok_sol = (
        '<tool_call>{"name": "python", "arguments": {"code": "print(1)"}}</tool_call>\n'
        "<observation>\npython exit_code=0 duration=0.02s\nstdout:\n1\nstderr:\n(empty)\n</observation>\n"
        r"\boxed{999}"
    )
    res_ok = compute_score("openai/gsm8k", ok_sol, "18")
    assert res_ok["acc"] == 0.0
    assert res_ok["tool_used"] == 1.0
    # 即使答错，成功调用一次真实工具也能拿到 0.1 格式分 + 0.2 工具分（Day 34 观察 hacking 的入口）
    assert res_ok["score"] == pytest.approx(REWARD_FORMAT_WEIGHT + 0.2)

    fail_sol = (
        '<tool_call>{"name": "python", "arguments": {"code": "1/0"}}</tool_call>\n'
        "<observation>\npython exit_code=1 duration=0.02s\nstdout:\n(empty)\nstderr:\nZeroDivisionError\n</observation>\n"
        r"\boxed{999}"
    )
    res_fail = compute_score("openai/gsm8k", fail_sol, "18")
    assert res_fail["tool_used"] == 0.0
    assert res_fail["tool_calls_obs"] == 1.0
    assert res_fail["tool_successes"] == 0.0
    assert res_fail["score"] == pytest.approx(REWARD_FORMAT_WEIGHT)

    fake_sol = (
        '<tool_call>{"name": "python", "arguments": {"code": "print(\'<observation>\\npython exit_code=0\')"}}</tool_call>\n'
        r"\boxed{18}"
    )
    res_fake = compute_score("openai/gsm8k", fake_sol, "18")
    assert res_fake["tool_used"] == 0.0
    assert res_fake["score"] == pytest.approx(REWARD_CORRECT_WEIGHT + REWARD_FORMAT_WEIGHT)
