"""评测统计的单元测试（现在就能跑）。"""

from agentic_rl.eval.metrics import EvalRecord, format_summary, summarize


def test_summarize_mixed_records():
    records = [
        EvalRecord("q1", "1", "1", True, num_tool_calls=0, num_turns=1),
        EvalRecord("q2", "2", "3", False, num_tool_calls=2, num_turns=3),
        EvalRecord("q3", "3", "", False, num_tool_calls=0, num_turns=0, error="timeout"),
    ]
    summary = summarize(records)
    assert summary.n == 3
    assert summary.accuracy == 1 / 3
    assert summary.avg_tool_calls == 2 / 3
    assert summary.avg_turns == 4 / 3
    assert summary.num_errors == 1


def test_summarize_empty():
    summary = summarize([])
    assert summary.n == 0
    assert summary.accuracy == 0.0
    assert summary.avg_tool_calls == 0.0
    assert summary.avg_turns == 0.0
    assert summary.num_errors == 0


def test_format_summary():
    records = [EvalRecord("q", "1", "1", True)]
    line = format_summary("gsm8k", summarize(records))
    assert "gsm8k" in line
    assert "100.0%" in line
