#!/usr/bin/env python3
"""生成 verl 工具版（多轮 rollout）的 GSM8K / MATH parquet（Day 30）。

    HF_ENDPOINT=https://hf-mirror.com .venv/bin/python scripts/build_tool_data.py \
        --dataset all --out-dir data/processed

输出 ``gsm8k_train_tool.parquet`` / ``math_train_tool.parquet``：和 CoT 版唯一的区别是
system prompt 换成工具版、``extra_info`` 里带上 ``tools_kwargs``。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl.data.math_datasets import DATA_SOURCES  # noqa: E402
from agentic_rl.data.tool_datasets import to_tool_parquet  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="all", choices=["gsm8k", "math", "all"])
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--split", default="train")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    names = list(DATA_SOURCES) if args.dataset == "all" else [args.dataset]
    for name in names:
        path = to_tool_parquet(
            name,
            Path(args.out_dir),
            split=args.split,
            limit=args.limit if name == "math" else None,
            seed=args.seed,
        )
        print(f"{name}: {path} ({path.stat().st_size / 2**20:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
