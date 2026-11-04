"""verl parquet 数据转换的单元测试（Day 23）。

不联网：只测 ``build_records`` / ``write_parquet``，下载和落盘由云端脚本负责触发。
"""

from __future__ import annotations

import pyarrow.parquet as pq

from agentic_rl.data.math_datasets import (
    GSM8K_DATASET,
    MAX_QUESTION_CHARS,
    build_records,
    write_parquet,
)

GSM8K_ROWS = [
    {"question": "Janet's ducks lay 16 eggs per day.  How much does she make?", "answer": "She makes 18.\n#### 18"},
    {"question": "What is 2 + 2?", "answer": "#### 4"},
]


def test_record_has_all_verl_fields():
    records = build_records(GSM8K_ROWS, "gsm8k")
    assert len(records) == 2

    record = records[0]
    assert record["data_source"] == GSM8K_DATASET
    assert [m["role"] for m in record["prompt"]] == ["system", "user"]
    assert record["prompt"][1]["content"] == "Janet's ducks lay 16 eggs per day. How much does she make?"
    assert record["ability"] == "math"
    assert record["reward_model"] == {"style": "rule", "ground_truth": "18"}
    assert record["extra_info"]["index"] == 0
    assert records[1]["extra_info"]["index"] == 1
    assert record["extra_info"]["answer"].endswith("#### 18")


def test_duplicates_and_long_questions_are_dropped():
    rows = [
        {"question": "What is 2 + 2?", "answer": "#### 4"},
        {"question": "What is 2 + 2?", "answer": "#### 4"},          # 重复
        {"question": "x" * (MAX_QUESTION_CHARS + 1), "answer": "#### 1"},  # 超长
        {"question": "What is 3 + 3?", "answer": "#### 6"},
    ]
    records = build_records(rows, "gsm8k")
    assert [r["reward_model"]["ground_truth"] for r in records] == ["4", "6"]
    assert [r["extra_info"]["index"] for r in records] == [0, 1]


def test_rows_without_extractable_answer_are_dropped():
    rows = [
        {"question": "no answer here", "answer": "nothing to extract"},
        {"question": "What is 5 + 5?", "answer": "#### 10"},
    ]
    records = build_records(rows, "gsm8k")
    assert len(records) == 1
    assert records[0]["reward_model"]["ground_truth"] == "10"


def test_math_ground_truth_is_extracted_from_solution():
    """MATH-lighteval 没有 answer 字段：ground truth 是 solution 里最后一个 boxed。"""
    rows = [{"question": "Compute 1/2.", "answer": r"所以 \boxed{\frac{1}{2}} 完毕"}]
    records = build_records(rows, "math")
    assert records[0]["reward_model"]["ground_truth"] == r"\frac{1}{2}"
    assert records[0]["data_source"] == "DigitalLearningGmbH/MATH-lighteval"


def test_parquet_roundtrip(tmp_path):
    path = write_parquet(build_records(GSM8K_ROWS, "gsm8k"), tmp_path / "gsm8k_train.parquet")
    table = pq.read_table(path)

    assert table.num_rows == 2
    assert set(table.column_names) >= {
        "data_source",
        "prompt",
        "ability",
        "reward_model",
        "extra_info",
    }

    row = table.to_pylist()[0]
    assert row["prompt"][0]["role"] == "system"
    assert row["reward_model"]["ground_truth"] == "18"
    assert row["extra_info"]["index"] == 0
