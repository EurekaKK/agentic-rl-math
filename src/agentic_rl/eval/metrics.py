"""评测统计（Day 17 实现，逻辑很小，先把接口定下来）。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class EvalRecord:
    """一条评测记录。``num_tool_calls`` 和 ``num_turns`` 对纯推理 baseline 记 0/1。"""

    question: str
    gold: str
    response: str
    correct: bool
    num_tool_calls: int = 0
    num_turns: int = 1
    error: str | None = None


@dataclass(frozen=True)
class EvalSummary:
    n: int
    accuracy: float
    avg_tool_calls: float
    avg_turns: float
    num_errors: int


def summarize(records: Sequence[EvalRecord]) -> EvalSummary:
    """准确率 = correct / n；工具调用和轮数取平均；error 单独计数。

    空列表返回 n=0、accuracy=0.0，不抛异常：评测脚本要能处理某个数据集为空的情况。
    """
    n = len(records)
    if n == 0:
        return EvalSummary(
            n=0,
            accuracy=0.0,
            avg_tool_calls=0.0,
            avg_turns=0.0,
            num_errors=0,
        )
    return EvalSummary(
        n=n,
        accuracy=sum(record.correct for record in records) / n,
        avg_tool_calls=sum(record.num_tool_calls for record in records) / n,
        avg_turns=sum(record.num_turns for record in records) / n,
        num_errors=sum(record.error is not None for record in records),
    )


def format_summary(name: str, summary: EvalSummary) -> str:
    """一行日志，直接写进结果表。"""
    return (
        f"{name}: n={summary.n} "
        f"acc={summary.accuracy:.1%} "
        f"tool_calls={summary.avg_tool_calls:.2f} "
        f"turns={summary.avg_turns:.2f} "
        f"errors={summary.num_errors}"
    )
