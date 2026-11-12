"""response_mask 报告的单元测试（Day 31）。

不装 verl：只测纯逻辑 —— 切段、判性质、格式化。真正的 mask 值由 verl 产生，
这里用的是「如果 mask 长这样，报告应该说什么」。
"""

from __future__ import annotations

import pytest

from agentic_rl.tools.mask_report import check_mask, format_mask_report, split_mask_segments

ALPHABET = "abcdefghijklmnopqrstuvwxyz"


def decode(ids: list[int]) -> str:
    return "".join(ALPHABET[i] for i in ids)


def test_split_groups_by_mask_value():
    segments = split_mask_segments([0, 1, 2, 3, 4], [1, 1, 0, 0, 1], decode)
    assert [(s.mask, s.token_count, s.text) for s in segments] == [
        (1, 2, "ab"),
        (0, 2, "cd"),
        (1, 1, "e"),
    ]


def test_split_rejects_length_mismatch():
    with pytest.raises(ValueError):
        split_mask_segments([0, 1], [1], decode)


def test_split_truncates_text():
    segments = split_mask_segments(list(range(10)), [1] * 10, decode, max_chars=4)
    assert segments[0].text == "abcd …(+6 chars)"


def test_check_mask_accepts_tool_observation():
    assert check_mask([1, 1, 1, 0, 0, 0, 1, 1], tools_called=True) == []


def test_check_mask_flags_tool_tokens_in_loss():
    problems = check_mask([1] * 8, tools_called=True)
    assert any("工具返回的 token 会进 loss" in problem for problem in problems)


def test_check_mask_flags_missing_generation_prefix():
    problems = check_mask([0, 1, 1], tools_called=True)
    assert any("mask[0] != 1" in problem for problem in problems)


def test_check_mask_flags_zeros_without_tool_calls():
    problems = check_mask([1, 1, 0, 0], tools_called=False)
    assert any("没有工具调用" in problem for problem in problems)


def test_check_mask_flags_empty_and_illegal_values():
    assert check_mask([], tools_called=False) == ["response_mask 是空的"]
    assert any("0/1 以外" in problem for problem in check_mask([1, 2], tools_called=False))


def test_format_report_lists_segments_and_verdict():
    report = format_mask_report(
        [0, 1, 2, 3], [1, 1, 0, 0], decode, tools_called=True, tool_time=1.25, num_turns=2
    )
    assert "response=4 tok (mask=1: 2, mask=0: 2, segments=2)" in report
    assert "tools=yes tool_time=1.25s" in report
    assert "mask=1 n=2" in report and "| ab" in report
    assert "ok: 工具观察段 mask=0" in report


def test_format_report_prints_problem():
    report = format_mask_report([0, 1, 2], [1, 1, 1], decode, tools_called=True)
    assert "!!! 工具被调用了" in report
