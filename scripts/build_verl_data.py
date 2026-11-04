#!/usr/bin/env python3
"""生成 verl 的 GSM8K / MATH parquet（Day 23）。

    HF_ENDPOINT=https://hf-mirror.com .venv/bin/python scripts/build_verl_data.py \
        --dataset all --out-dir data/processed

输出 ``gsm8k_train.parquet`` / ``math_train.parquet``，字段见
:mod:`agentic_rl.data.math_datasets`。数据不进仓库：``data/`` 被 .gitignore 忽略。
云端把 ``--out-dir`` 指到数据盘（例如 ``/root/data/processed``）即可。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl.data.math_datasets import DATA_SOURCES, to_verl_parquet  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="all", choices=["gsm8k", "math", "all"])
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--split", default="train")
    parser.add_argument("--limit", type=int, default=None, help="只取这么多条（MATH 用）")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    names = list(DATA_SOURCES) if args.dataset == "all" else [args.dataset]
    for name in names:
        path = to_verl_parquet(
            name,
            Path(args.out_dir),
            split=args.split,
            limit=args.limit if name == "math" else None,
            seed=args.seed,
        )
        size_mb = path.stat().st_size / 2**20
        print(f"{name}: {path} ({size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
