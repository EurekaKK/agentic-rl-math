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


def test_sft_tool_parquet_builder_roundtrip(tmp_path):
    """老师轨迹 → SFT parquet：显式 schema、system 替换、assistant 段可被 trainer 认出来。"""
    import importlib.util
    import json as _json
    import sys as _sys

    import pytest as _pytest

    _pytest.importorskip("pyarrow")
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    _sys.path.insert(0, str(repo / "src"))

    spec = importlib.util.spec_from_file_location(
        "build_sft_tool_parquet", repo / "scripts" / "build_sft_tool_parquet.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 一条带工具调用的轨迹 + 一条不调用的（键集合不同，正是 arrow 容易炸的地方）
    traces = [
        {
            "id": "1", "dataset": "gsm8k", "gold": "3", "mode": "verify", "n_calls": 1,
            "messages": [
                {"role": "system", "content": "老师自己的指令"},
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "",
                 "tool_calls": [{"id": "c1", "type": "function",
                                 "function": {"name": "python", "arguments": "{\"code\":\"print(1)\"}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "<observation/>"},
                {"role": "assistant", "content": "\\boxed{3}"},
            ],
        },
        {
            "id": "2", "dataset": "gsm8k", "gold": "5", "mode": "no-call", "n_calls": 0,
            "messages": [
                {"role": "system", "content": "老师自己的指令"},
                {"role": "user", "content": "q2"},
                {"role": "assistant", "content": "\\boxed{5}"},
            ],
        },
    ]
    src = tmp_path / "traces.jsonl"
    src.write_text("\n".join(_json.dumps(t, ensure_ascii=False) for t in traces) + "\n")

    # 用 --val-ratio 0 避免切分，方便断言
    argv = ["build_sft_tool_parquet.py", "--in", str(src), "--out-dir", str(tmp_path),
            "--prefix", "t", "--val-ratio", "0", "--nocall-ratio", "1.0",
            "--tokenizer", str(tmp_path / "missing")]
    old = _sys.argv
    _sys.argv = argv
    try:
        assert mod.main() == 0
    finally:
        _sys.argv = old

    import pyarrow.parquet as pq

    table = pq.read_table(tmp_path / "t_train.parquet")
    assert "messages" in table.column_names and "tools" not in table.column_names
    rows = table.to_pylist()
    assert len(rows) == 2
    # system 被替换成 RL 用的那一段（老师自己的指令不能进学生）
    from agentic_rl.prompts import REACT_TOOL_SYSTEM_PROMPT

    assert all(r["messages"][0]["content"] == REACT_TOOL_SYSTEM_PROMPT for r in rows)
    called = next(r for r in rows if r["n_calls"] == 1)
    assert called["messages"][2]["tool_calls"][0]["function"]["name"] == "python"
    assert called["messages"][3]["tool_call_id"] == "c1"
    quiet = next(r for r in rows if r["n_calls"] == 0)
    assert quiet["messages"][1]["tool_calls"] is None  # 键存在但为 null，arrow 不会炸
