"""拒绝采样 -> SFT 数据（Day 26 实现）。

流程：

1. 用当前基座模型对训练题采样 ``k`` 条回答（vLLM，temperature > 0）；
2. 用 Day 16 的判分器筛出答对的轨迹；
3. 可选：按长度、格式、工具调用次数过滤；
4. 整理成 SFT 的对话格式，只对 assistant 的 token 算 loss。

这一步是 **baseline 3：SFT** 的数据来源，和纯推理 GRPO、带工具 GRPO 用同一批题。
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from agentic_rl.eval.datasets import Problem
from agentic_rl.eval.metrics import Completion
from agentic_rl.prompts import COT_SYSTEM_PROMPT
from agentic_rl.rewards.answer import grade

Message = dict[str, str]
RenderFn = Callable[[Sequence[Message]], str]
GenerateFn = Callable[[Sequence[str]], Sequence[Sequence[Completion | str]]]


@dataclass(frozen=True)
class SFTRecord:
    """一条保留下来、可以拿去做 SFT 的轨迹。"""

    problem_id: str
    messages: list[Message]
    gold: str
    dataset: str


def rejection_sample(
    problems: Sequence[Problem],
    *,
    render: RenderFn,
    generate: GenerateFn,
    n: int = 4,
    max_per_problem: int | None = None,
    drop_truncated: bool = True,
    out_path: str | Path | None = None,
) -> list[SFTRecord]:
    """对每道题采样 ``n`` 条，只保留「答对且没被截断」的轨迹。

    三个过滤条件，每个都有理由：

    - **答对**：错答案进 SFT 数据等于把错误示范教给模型；
    - **没截断**（``finish_reason != "length"``）：截断的回答结尾是半句话，学它会把
      「话没说完」也当成正常结束；
    - **同题去重**：n 条里答对的往往高度相似，重复太多会让 SFT 过拟合到少量题。

    ``max_per_problem`` 限制每题最多留几条（默认不限制，用去重兜底）。

    返回的记录带完整 messages（system + user + assistant），直接能写成 SFT 数据。
    """
    prompts: list[str] = []
    for problem in problems:
        prompts.append(render(_initial_messages(problem.question)))

    batched = generate(prompts)
    if len(batched) != len(problems):
        raise ValueError(f"生成结果数量不对：{len(batched)} vs {len(problems)}")

    records: list[SFTRecord] = []
    for problem, samples in zip(problems, batched, strict=True):
        kept: list[SFTRecord] = []
        seen: set[str] = set()
        for sample in samples:
            completion = _as_completion(sample)
            if drop_truncated and completion.finish_reason == "length":
                continue
            if not grade(completion.text, problem.gold, problem.dataset).correct:
                continue
            signature = " ".join(completion.text.split())
            if signature in seen:
                continue
            seen.add(signature)
            kept.append(
                SFTRecord(
                    problem_id=problem.id,
                    messages=_initial_messages(problem.question)
                    + [{"role": "assistant", "content": completion.text}],
                    gold=problem.gold,
                    dataset=problem.dataset,
                )
            )
        if max_per_problem is not None:
            kept = kept[:max_per_problem]
        records.extend(kept)

    if out_path is not None:
        save_sft_records(records, out_path)
    return records


def _initial_messages(question: str) -> list[Message]:
    return [
        {"role": "system", "content": COT_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def _as_completion(sample: Completion | str) -> Completion:
    if isinstance(sample, str):
        return Completion(text=sample)
    return sample


def save_sft_records(records: Sequence[SFTRecord], path: str | Path) -> Path:
    """写成 jsonl：一行一条 ``{"problem_id", "messages", "gold", "dataset"}``。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            payload = {
                "problem_id": record.problem_id,
                "messages": record.messages,
                "gold": record.gold,
                "dataset": record.dataset,
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return path
