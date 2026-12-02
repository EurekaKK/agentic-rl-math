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


def test_selective_reward_off_by_default():
    """选择性奖励默认关闭（主实验口径不变）。"""
    import os
    from agentic_rl.rewards.verl_reward import compute_score
    os.environ.pop("AGENTIC_RL_SELECTIVE_REWARD_WEIGHT", None)
    r = compute_score(solution_str="The answer is \\boxed{5}.", ground_truth="5", data_source="gsm8k")
    assert "selective_bonus" in r
    assert r["selective_bonus"] == 0.0


def test_selective_reward_rewards_calling_when_needed(monkeypatch):
    """该调（多步算术）且调了 → +w；该调没调 → −w。"""
    from agentic_rl.rewards.verl_reward import compute_score
    monkeypatch.setenv("AGENTIC_RL_SELECTIVE_REWARD_WEIGHT", "0.2")
    text = "Compute 1234567 ÷ 23. <tool_call>{\"name\":\"python\",\"arguments\":{\"code\":\"print(1234567//23)\"}}</tool_call> <observation>python exit_code=0</observation> \\boxed{53677}"
    r = compute_score(solution_str=text, ground_truth="53677", data_source="gsm8k", extra_info={"task_family": "big_div"})
    assert r["selective_bonus"] == 0.2
    text2 = "Compute 1234567 ÷ 23. \\boxed{53677}"
    r2 = compute_score(solution_str=text2, ground_truth="53677", data_source="gsm8k", extra_info={"task_family": "big_div"})
    assert r2["selective_bonus"] == -0.2


def test_selective_reward_penalizes_unnecessary_calls(monkeypatch):
    """不该调（一步算术）却调了 → −w×0.25（默认比例，和 Day 41 那组一致）。"""
    from agentic_rl.rewards.verl_reward import compute_score
    monkeypatch.setenv("AGENTIC_RL_SELECTIVE_REWARD_WEIGHT", "0.2")
    monkeypatch.delenv("AGENTIC_RL_SELECTIVE_PENALTY_RATIO", raising=False)
    text = "Compute 5 × 7. <tool_call>{\"name\":\"python\",\"arguments\":{\"code\":\"print(5*7)\"}}</tool_call> <observation>python exit_code=0</observation> \\boxed{35}"
    r = compute_score(solution_str=text, ground_truth="35", data_source="gsm8k", extra_info={"task_family": "big_mul"})
    assert r["selective_bonus"] == -0.05


def test_selective_penalty_ratio_symmetric(monkeypatch):
    """E8：ratio=1.0 时「不该调却调了」与「该调却没调」惩罚同量级。"""
    from agentic_rl.rewards.verl_reward import compute_score
    monkeypatch.setenv("AGENTIC_RL_SELECTIVE_REWARD_WEIGHT", "0.2")
    monkeypatch.setenv("AGENTIC_RL_SELECTIVE_PENALTY_RATIO", "1.0")
    called = "Compute 5 × 7. <tool_call>{\"name\":\"python\",\"arguments\":{\"code\":\"print(5*7)\"}}</tool_call> \\boxed{35}"
    r_call = compute_score(
        solution_str=called, ground_truth="35", data_source="gsm8k", extra_info={"task_family": "easy"}
    )
    assert r_call["selective_bonus"] == -0.2
    # 对称：该调没调也是 −w
    missed = "Compute 1234567 ÷ 23. \\boxed{53677}"
    r_miss = compute_score(
        solution_str=missed, ground_truth="53677", data_source="gsm8k", extra_info={"task_family": "big_div"}
    )
    assert r_miss["selective_bonus"] == -0.2
    # 不该调且没调 → 0；不调用本身就够好了，不再额外加钱
    quiet = "Compute 5 × 7. \\boxed{35}"
    r_quiet = compute_score(
        solution_str=quiet, ground_truth="35", data_source="gsm8k", extra_info={"task_family": "easy"}
    )
    assert r_quiet["selective_bonus"] == 0.0


def test_selective_penalty_ratio_clamped_input(monkeypatch):
    """ratio 读不到/写错时退回 0.25，不让权重静默变成 0（Day 41 的教训：配置没生效最难查）。"""
    from agentic_rl.rewards.verl_reward import compute_score
    monkeypatch.setenv("AGENTIC_RL_SELECTIVE_REWARD_WEIGHT", "0.2")
    monkeypatch.setenv("AGENTIC_RL_SELECTIVE_PENALTY_RATIO", "not-a-number")
    text = "Compute 5 × 7. <tool_call>{\"name\":\"python\",\"arguments\":{\"code\":\"print(5*7)\"}}</tool_call> \\boxed{35}"
    r = compute_score(solution_str=text, ground_truth="35", data_source="gsm8k", extra_info={"task_family": "easy"})
    assert r["selective_bonus"] == -0.05


def test_task_family_classification():
    from agentic_rl.rewards.verl_reward import _task_family
    assert _task_family("Compute 6273 × 6543") == "big_mul"
    assert _task_family("Compute 1234567 ÷ 23") == "big_div"
    assert _task_family("Add: 1 + 2 + 3 + 4 + 5 + 6") == "long_sum"
    assert _task_family("Compute 5^8 mod 123") == "mod_pow"
    assert _task_family("Let x_0 = 2, x_(k+1) = 3*x_k + 5") == "iterate"


def test_call_cost_charges_each_execution(monkeypatch):
    """E-cost：每次真实执行扣 δ，与家族无关（这是三档家族惩罚都失败后的新机制）。"""
    from agentic_rl.rewards.verl_reward import compute_score

    monkeypatch.setenv("AGENTIC_RL_CALL_COST", "0.3")
    one = (
        "Compute 5 x 7. <tool_call>{\"name\":\"python\",\"arguments\":{\"code\":\"print(35)\"}}</tool_call>"
        " <observation>python exit_code=0</observation> \\boxed{35}"
    )
    r1 = compute_score(solution_str=one, ground_truth="35", data_source="gsm8k")
    assert r1["n_calls"] == 1.0
    assert r1["call_cost"] == pytest.approx(-0.3)

    two = (
        "Compute 5 x 7. <tool_call>{\"name\":\"python\",\"arguments\":{\"code\":\"print(5)\"}}</tool_call>"
        " <observation>python exit_code=0</observation>"
        " <tool_call>{\"name\":\"python\",\"arguments\":{\"code\":\"print(35)\"}}</tool_call>"
        " <observation>python exit_code=0</observation> \\boxed{35}"
    )
    r2 = compute_score(solution_str=two, ground_truth="35", data_source="gsm8k")
    assert r2["n_calls"] == 2.0
    assert r2["call_cost"] == pytest.approx(-0.6)

    quiet = compute_score(solution_str="Compute 5 x 7. \\boxed{35}", ground_truth="35", data_source="gsm8k")
    assert quiet["call_cost"] == 0.0
    # 「调一次且答对」仍然高于「不调但答错」——收费不能把工具一刀切死
    wrong_quiet = compute_score(solution_str="Compute 5 x 7. \\boxed{34}", ground_truth="35", data_source="gsm8k")
    assert r1["score"] > wrong_quiet["score"]


def test_call_cost_defaults_to_zero(monkeypatch):
    """不设 AGENTIC_RL_CALL_COST 时行为完全不变（主实验口径不受影响）。"""
    from agentic_rl.rewards.verl_reward import compute_score

    monkeypatch.delenv("AGENTIC_RL_CALL_COST", raising=False)
    text = (
        "Compute 5 x 7. <tool_call>{\"name\":\"python\",\"arguments\":{\"code\":\"print(35)\"}}</tool_call>"
        " <observation>python exit_code=0</observation> \\boxed{35}"
    )
    r = compute_score(solution_str=text, ground_truth="35", data_source="gsm8k")
    assert r["call_cost"] == 0.0
    assert r["score"] == pytest.approx(1.1)
