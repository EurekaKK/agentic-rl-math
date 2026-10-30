"""评测记录与统计（Day 17）。

一条 :class:`EvalRecord` 是「一道题 + 一条回答 + 判分结果」。全部记录落成 jsonl，
统计只是对记录做聚合，所以：

- 结果文件本身就是原始数据，出了问题可以事后重判，不用重跑生成；
- ``summarize`` 不关心记录从哪来（生成、缓存、还是手写），本地就能测。

:class:`Completion` 是「生成 → 判分」之间的数据：除了文本，还带 vLLM 的
``finish_reason``。只有它能区分「模型不会做」和「模型没写完就被截断」——两者都判错，
但含义完全不同：前者要改模型/数据，后者要改 ``max_tokens``。
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class Completion:
    """一条生成结果。``finish_reason`` 是 vLLM 的原样值：``stop`` / ``length`` / ..."""

    text: str
    finish_reason: str | None = None
    num_tokens: int | None = None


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
    id: str = ""
    sample_idx: int = 0
    dataset: str = ""
    finish_reason: str | None = None

    @property
    def truncated(self) -> bool:
        """撞到 ``max_tokens`` 上限。不一定是错（答案可能已经写在前面），要结合 error 看。"""
        return self.finish_reason == "length"

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "EvalRecord":
        known = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in known})


@dataclass(frozen=True)
class EvalSummary:
    n: int
    accuracy: float
    avg_tool_calls: float
    avg_turns: float
    num_errors: int
    num_truncated: int = 0


def summarize(records: Sequence[EvalRecord]) -> EvalSummary:
    """准确率 = correct / n；工具调用和轮数取平均；error 和截断单独计数。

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
            num_truncated=0,
        )
    return EvalSummary(
        n=n,
        accuracy=sum(record.correct for record in records) / n,
        avg_tool_calls=sum(record.num_tool_calls for record in records) / n,
        avg_turns=sum(record.num_turns for record in records) / n,
        num_errors=sum(record.error is not None for record in records),
        num_truncated=sum(record.truncated for record in records),
    )


def format_summary(name: str, summary: EvalSummary) -> str:
    """一行日志，直接写进结果表。"""
    return (
        f"{name}: n={summary.n} "
        f"acc={summary.accuracy:.1%} "
        f"tool_calls={summary.avg_tool_calls:.2f} "
        f"turns={summary.avg_turns:.2f} "
        f"errors={summary.num_errors} "
        f"truncated={summary.num_truncated}"
    )


def save_records(records: Iterable[EvalRecord], path: str | Path) -> Path:
    """把记录写成 jsonl（一行一条），方便 ``grep``、``jq`` 和事后重判。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record.as_dict(), ensure_ascii=False) + "\n")
    return path


def load_records(path: str | Path) -> list[EvalRecord]:
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        return [EvalRecord.from_dict(json.loads(line)) for line in f if line.strip()]
