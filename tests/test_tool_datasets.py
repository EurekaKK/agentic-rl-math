"""工具版数据的单元测试（Day 30）。

只测「和 CoT 版不同的那两处」：system prompt 和 extra_info.tools_kwargs；
题目、gold、index 的逻辑由 math_datasets 的测试覆盖。
"""

from __future__ import annotations

import pyarrow.parquet as pq

from agentic_rl.data.math_datasets import write_parquet
from agentic_rl.data.tool_datasets import (
    build_tool_records,
    default_tools_kwargs,
    to_tool_parquet,
)
from agentic_rl.prompts import REACT_TOOL_SYSTEM_PROMPT


ROWS = [
    {"question": "Natalia sold clips to 48 friends...", "answer": "... #### 72"},
    {"question": "What is 12 * 12?", "answer": "12*12 = 144 #### 144"},
]


def test_prompt_uses_tool_system_prompt():
    records = build_tool_records(ROWS, "gsm8k")
    assert records[0]["prompt"][0]["role"] == "system"
    assert records[0]["prompt"][0]["content"] == REACT_TOOL_SYSTEM_PROMPT
    assert "fresh process" in REACT_TOOL_SYSTEM_PROMPT


def test_extra_info_carries_tools_kwargs():
    records = build_tool_records(ROWS, "gsm8k")
    extra = records[0]["extra_info"]
    assert extra["need_tools_kwargs"] is True
    kwargs = extra["tools_kwargs"]["python"]["create_kwargs"]
    assert set(kwargs) == {"timeout_s", "memory_mb", "max_output_chars"}
    assert kwargs["timeout_s"] > 0


def test_custom_tools_kwargs_override():
    custom = {"python": {"create_kwargs": {"timeout_s": 1.0, "memory_mb": 64, "max_output_chars": 100}}}
    records = build_tool_records(ROWS, "gsm8k", tools_kwargs=custom)
    assert records[0]["extra_info"]["tools_kwargs"] == custom


def test_gold_still_extracted():
    records = build_tool_records(ROWS, "gsm8k")
    assert [r["reward_model"]["ground_truth"] for r in records] == ["72", "144"]
    assert [r["extra_info"]["index"] for r in records] == [0, 1]


def test_default_tools_kwargs_shape():
    kwargs = default_tools_kwargs()
    assert list(kwargs) == ["python"]
    assert "create_kwargs" in kwargs["python"]


def test_write_parquet_roundtrip(tmp_path):
    records = build_tool_records(ROWS, "gsm8k")
    path = write_parquet(records, tmp_path / "tool.parquet")
    rows = pq.read_table(path).to_pylist()
    assert rows[0]["extra_info"]["need_tools_kwargs"] is True
    assert rows[0]["prompt"][0]["content"] == REACT_TOOL_SYSTEM_PROMPT


def test_rewrite_cot_parquet_avoids_network(tmp_path):
    """盘上已有 CoT 版时只做改造：prompt 换掉、tools_kwargs 补上、index 不动。"""
    from agentic_rl.data.math_datasets import build_records

    src = tmp_path / "gsm8k_train.parquet"
    write_parquet(build_records(ROWS, "gsm8k"), src)

    out = to_tool_parquet("gsm8k", tmp_path, from_cot=src)
    assert out.name == "gsm8k_train_tool.parquet"
    rows = pq.read_table(out).to_pylist()
    assert rows[0]["prompt"][0]["content"] == REACT_TOOL_SYSTEM_PROMPT
    assert rows[0]["prompt"][1]["role"] == "user"
    assert rows[0]["extra_info"]["need_tools_kwargs"] is True
    assert "python" in rows[0]["extra_info"]["tools_kwargs"]
    # index 与 ground_truth 必须原样保留（GRPO 用它分组、reward 用它判分）
    assert [row["extra_info"]["index"] for row in rows] == [0, 1]
    assert rows[0]["reward_model"]["ground_truth"] == "72"
