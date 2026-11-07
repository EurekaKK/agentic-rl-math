#!/usr/bin/env python3
"""把拒绝采样的 jsonl 转成 verl SFT trainer 要的 parquet（Day 27）。

    python scripts/build_sft_parquet.py \
        --inputs results/sft_gsm8k_2000.jsonl results/sft_math_1500.jsonl \
        --out data/processed/sft_train.parquet

parquet 只需要 ``messages`` 列（list of {role, content}）；额外带上
``enable_thinking``（Qwen3 关思考，和评测一致）和溯源字段。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--val-ratio", type=float, default=0.02, help="留多少做验证集")
    args = parser.parse_args()

    rows = []
    for path in args.inputs:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            messages = record["messages"]
            if messages[-1]["role"] != "assistant":
                continue
            rows.append(
                {
                    "messages": messages,
                    "enable_thinking": False,
                    "problem_id": str(record.get("problem_id", "")),
                    "dataset": record.get("dataset", ""),
                }
            )

    val_size = max(1, int(len(rows) * args.val_ratio))
    train_rows, val_rows = rows[val_size:], rows[:val_size]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(train_rows), out)
    val_path = out.with_name(out.stem + "_val.parquet")
    pq.write_table(pa.Table.from_pylist(val_rows), val_path)

    print(f"训练 {len(train_rows)} 条 → {out}")
    print(f"验证 {len(val_rows)} 条 → {val_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
