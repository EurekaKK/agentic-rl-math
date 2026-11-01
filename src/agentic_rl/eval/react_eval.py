"""ReAct 批量评测（Day 20，baseline 1）。

和 :mod:`agentic_rl.agent.react` 的区别：那一个是「一道题走到底」的调试版，这一个是
**按轮批量生成**的评测版——

```text
active = 所有题
for turn in 1..max_turns:
    prompts = [render(活着的对话)]
    outputs = generate(prompts)            # 一次 vLLM 调用，批量吃满 GPU
    没发起工具调用的 -> 出答案，写记录
    发起了的        -> 执行沙箱、拼 observation、留到下一轮
```

为什么必须批量：vLLM 的吞吐来自批处理。按题一条条跑，500 道题 × 多轮会把 GPU 大部分时间
花在等单个请求上；按轮批量后，每一轮都是一个大 batch，轮数只是 batch 数。

和 Day 17 的 :func:`agentic_rl.eval.run.evaluate` 共用 :class:`EvalRecord` 和 ``summarize``，
所以 baseline 0（单轮）和 baseline 1（多轮）的统计、落盘、判分完全一致。

接口沿用注入：``render``（messages -> prompt 字符串）、``generate``（prompt 列表 -> Completion）、
``execute``（代码 -> ExecResult）。本地用假函数就能测，不需要 GPU。
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from agentic_rl.agent.parse import format_observation, parse_tool_call
from agentic_rl.agent.react import Message, Step
from agentic_rl.eval.datasets import Problem
from agentic_rl.eval.metrics import (
    Completion,
    EvalRecord,
    EvalSummary,
    summarize,
)
from agentic_rl.prompts import REACT_SYSTEM_PROMPT
from agentic_rl.rewards.answer import grade
from agentic_rl.sandbox.python_exec import ExecResult, run_python

RenderFn = Callable[[Sequence[Message]], str]
GenerateFn = Callable[[Sequence[str]], Sequence[Completion | str]]
ToolFn = Callable[[str], ExecResult]


@dataclass
class _Trajectory:
    problem: Problem
    messages: list[Message]
    steps: list[Step] = field(default_factory=list)
    last_response: str = ""
    finish_reason: str | None = None


def evaluate_react(
    problems: Sequence[Problem],
    *,
    render: RenderFn,
    generate: GenerateFn,
    max_turns: int = 4,
    system_prompt: str = REACT_SYSTEM_PROMPT,
    execute: ToolFn = run_python,
    out_path: str | Path | None = None,
) -> tuple[list[EvalRecord], EvalSummary]:

    """跑 ReAct 评测，返回 ``(records, summary)``。

    ``max_turns`` 是模型调用轮数上限：达到上限还在调工具的记录标 ``error="max_turns"``，
    判分时按最后一条输出尽力抽答案——和调试版的语义保持一致。
    """
    active = [
        _Trajectory(
            problem=problem,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": problem.question},
            ],
        )
        for problem in problems
    ]
    records: list[EvalRecord] = []

    handle = None
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        handle = out_path.open("w", encoding="utf-8")

    try:
        for turn in range(1, max_turns + 1):
            if not active:
                break
            prompts = [render(traj.messages) for traj in active]
            outputs = generate(prompts)
            if len(outputs) != len(active):
                raise ValueError(
                    f"生成结果数量不对：{len(outputs)} vs {len(active)} 条活对话"
                )

            waiting: list[_Trajectory] = []
            for traj, output in zip(active, outputs, strict=True):
                completion = _as_completion(output)
                traj.last_response = completion.text
                traj.finish_reason = completion.finish_reason
                traj.messages.append({"role": "assistant", "content": completion.text})

                call = parse_tool_call(completion.text)
                if call is None:
                    error = None if completion.text.strip() else "empty_response"
                    records.append(_to_record(traj, num_turns=turn, error=error))
                    _write(handle, records[-1])
                    continue

                observation = format_observation(execute(call.code))
                traj.steps.append(
                    Step(thought=call.thought, code=call.code, observation=observation)
                )
                traj.messages.append({"role": "user", "content": observation})
                waiting.append(traj)

            active = waiting

        for traj in active:
            records.append(_to_record(traj, num_turns=max_turns, error="max_turns"))
            _write(handle, records[-1])
    finally:
        if handle is not None:
            handle.close()

    records.sort(key=lambda record: (record.id, record.sample_idx))
    return records, summarize(records)


def _to_record(traj: _Trajectory, *, num_turns: int, error: str | None) -> EvalRecord:
    """判分用 Day 16 的 ``grade``，和 baseline 0 走同一套抽取器和 error 约定。"""
    base = {
        "question": traj.problem.question,
        "gold": traj.problem.gold,
        "response": traj.last_response,
        "id": traj.problem.id,
        "dataset": traj.problem.dataset,
        "num_tool_calls": len(traj.steps),
        "num_turns": num_turns,
        "finish_reason": traj.finish_reason,
    }
    if error is not None:
        return EvalRecord(correct=False, error=error, **base)
    if not traj.last_response.strip():
        return EvalRecord(correct=False, error="empty_response", **base)
    try:
        result = grade(traj.last_response, traj.problem.gold, traj.problem.dataset)
    except Exception as exc:  # 判分器不该崩，但崩了也要留下现场
        return EvalRecord(correct=False, error=f"{type(exc).__name__}: {exc}", **base)

    error = None
    if traj.finish_reason == "length" and result.pred.normalized is None:
        error = "truncated"
    return EvalRecord(correct=result.correct, error=error, **base)


def _as_completion(output: Completion | str) -> Completion:
    if isinstance(output, str):
        return Completion(text=output)
    return output


def _write(handle, record: EvalRecord) -> None:
    if handle is not None:
        handle.write(json.dumps(record.as_dict(), ensure_ascii=False) + "\n")
        handle.flush()
