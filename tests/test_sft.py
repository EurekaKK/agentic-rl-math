"""拒绝采样的单元测试（Day 26）。

只测过滤逻辑：答对、没截断、去重、上限、落盘。生成函数用假的，不需要模型。
"""

from __future__ import annotations

import json

from agentic_rl.data.sft import rejection_sample
from agentic_rl.eval.datasets import Problem
from agentic_rl.eval.metrics import Completion


def _problem(idx: int, gold: str = "18") -> Problem:
    return Problem(id=str(idx), question=f"question {idx}", gold=gold, dataset="gsm8k")


def _render(messages) -> str:
    return "\n".join(message["content"] for message in messages)


def _generate(samples_per_prompt):
    def generate(prompts):
        assert len(prompts) == len(samples_per_prompt)
        return samples_per_prompt

    return generate


def test_keeps_only_correct_untruncated():
    samples = [
        [
            Completion(text=r"so \boxed{18}"),
            Completion(text=r"so \boxed{18}", finish_reason="length"),  # 截断，丢弃
            Completion(text=r"so \boxed{24}"),                          # 错，丢弃
        ],
        [Completion(text=r"so \boxed{7}")],                              # 错，丢弃
    ]
    records = rejection_sample(
        [_problem(1), _problem(2)], render=_render, generate=_generate(samples), n=3
    )
    assert len(records) == 1
    assert records[0].problem_id == "1"
    assert records[0].messages[-1]["role"] == "assistant"
    assert records[0].messages[0]["role"] == "system"


def test_deduplicates_identical_answers():
    samples = [
        [
            Completion(text=r"so \boxed{18}"),
            Completion(text=r"so \boxed{18}"),   # 与第一条相同
            Completion(text=r"therefore \boxed{18}"),
        ]
    ]
    records = rejection_sample([_problem(1)], render=_render, generate=_generate(samples), n=3)
    assert len(records) == 2


def test_max_per_problem_caps_records():
    samples = [
        [Completion(text=r"a \boxed{18}"), Completion(text=r"b \boxed{18}"), Completion(text=r"c \boxed{18}")]
    ]
    records = rejection_sample(
        [_problem(1)], render=_render, generate=_generate(samples), n=3, max_per_problem=2
    )
    assert len(records) == 2


def test_writes_jsonl(tmp_path):
    out = tmp_path / "sft.jsonl"
    samples = [[Completion(text=r"so \boxed{18}")]]
    rejection_sample([_problem(1)], render=_render, generate=_generate(samples), out_path=out)

    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["problem_id"] == "1"
    assert rows[0]["gold"] == "18"
    assert [m["role"] for m in rows[0]["messages"]] == ["system", "user", "assistant"]
