"""ReAct 批量评测的单元测试（Day 20）。

用假的 ``render``/``generate``/``execute`` 测批量循环：哪一轮生成了几条、谁被淘汰、
轮数上限怎么记、记录怎么落盘。不需要 GPU，也不需要真子进程（另有一条用真沙箱）。
"""

from __future__ import annotations

import json

from agentic_rl.eval.datasets import Problem
from agentic_rl.eval.metrics import Completion
from agentic_rl.eval.react_eval import evaluate_react


def _problem(idx: int, gold: str = "42") -> Problem:
    return Problem(id=str(idx), question=f"question {idx}", gold=gold, dataset="gsm8k")


def _call(code: str, thought: str = "") -> str:
    payload = json.dumps({"name": "python", "arguments": {"code": code}})
    return f"{thought}\n<tool_call>\n{payload}\n</tool_call>"


class RoundGenerate:
    """第 i 次调用返回 ``rounds[i]``，同时记下每轮 batch 的大小。"""

    def __init__(self, rounds: list[list[str]]) -> None:
        self.rounds = rounds
        self.batch_sizes: list[int] = []

    def __call__(self, prompts):
        self.batch_sizes.append(len(prompts))
        return self.rounds.pop(0)


def _render(messages) -> str:
    return "\n".join(message["content"] for message in messages)


def _fake_execute(code: str):
    from agentic_rl.sandbox.python_exec import ExecResult

    return ExecResult(stdout="42\n", stderr="", exit_code=0, timed_out=False, duration_s=0.01)


def test_mixed_trajectories():
    problems = [_problem(1), _problem(2), _problem(3)]
    generate = RoundGenerate(
        [
            [_call("print(6 * 7)"), "答案是 \\boxed{42}", _call("print(1)")],
            ["答案是 \\boxed{42}", _call("print(2)")],
        ]
    )
    records, summary = evaluate_react(
        problems,
        render=_render,
        generate=generate,
        max_turns=2,
        execute=_fake_execute,
    )

    # 第 1 轮 3 条活对话，第 2 轮只剩 2 条（第 2 题已出答案）
    assert generate.batch_sizes == [3, 2]

    by_id = {record.id: record for record in records}
    assert by_id["1"].num_turns == 2 and by_id["1"].num_tool_calls == 1
    assert by_id["2"].num_turns == 1 and by_id["2"].num_tool_calls == 0
    assert by_id["3"].error == "max_turns" and by_id["3"].num_tool_calls == 2
    assert by_id["1"].correct and by_id["2"].correct and not by_id["3"].correct
    assert summary.n == 3


def test_writes_jsonl_while_running(tmp_path):
    out = tmp_path / "react.jsonl"
    evaluate_react(
        [_problem(1)],
        render=_render,
        generate=RoundGenerate([["答案是 \\boxed{42}"]]),
        max_turns=2,
        execute=_fake_execute,
        out_path=out,
    )
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["correct"] is True and rows[0]["num_turns"] == 1


def test_empty_response_is_recorded():
    records, _ = evaluate_react(
        [_problem(1)],
        render=_render,
        generate=RoundGenerate([[""]]),
        max_turns=2,
        execute=_fake_execute,
    )
    assert records[0].error == "empty_response"
    assert records[0].correct is False


def test_truncated_completion_is_flagged():
    records, _ = evaluate_react(
        [_problem(1)],
        render=_render,
        generate=RoundGenerate([[Completion(text="I was thinking", finish_reason="length")]]),
        max_turns=2,
        execute=_fake_execute,
    )
    assert records[0].error == "truncated"
    assert records[0].truncated is True


def test_observations_are_fed_back():
    """第二轮的 prompt 里要能看到第一轮的 observation（含 stdout）。"""
    seen: list[str] = []

    def generate(prompts):
        seen.extend(prompts)
        return [_call("print(6 * 7)")] if len(seen) == 1 else ["答案是 \\boxed{42}"]

    records, _ = evaluate_react(
        [_problem(1)],
        render=_render,
        generate=generate,
        max_turns=3,
        execute=_fake_execute,
    )
    assert "<observation>" in seen[1] and "42" in seen[1]
    assert records[0].num_tool_calls == 1
    assert records[0].correct is True


def test_real_sandbox_integration():
    calls: list[str] = []

    def generate(prompts):
        calls.append(prompts[0])
        if len(calls) == 1:
            return [_call("print(123 * 456)")]
        return ["答案是 \\boxed{56088}"]

    records, _ = evaluate_react(
        [_problem(1, gold="56088")],
        render=_render,
        generate=generate,
        max_turns=3,
    )
    assert "56088" in calls[1]  # 沙箱的真实 stdout 回到了第二轮 prompt
    assert records[0].correct is True
    assert records[0].num_tool_calls == 1
