"""把 musttool 题集混进 verl 的训练 parquet。

为什么要混：`_task_family` 只认多步算术，GSM8K/MATH 里 87.5% 的题被判成 unknown，
选择性奖励在这些样本上恒为 0（2026-11-25 实测 128 条里只有 16 条 big_div），
所以纯 GSM8K/MATH 训练时奖励几乎不产生梯度。这里把 musttool 的 6 个家族按倍数
复制进训练集，让「该调」和「不该调」两边都有梯度。

用法（在数据所在机器上）::

    python scripts/build_mix_data.py \
        --gsm data/processed/gsm8k_train_tool.parquet \
        --math data/processed/math_train_tool.parquet \
        --musttool data/datasets/musttool.jsonl \
        --musttool-repeat 15 \
        --out data/processed/mix_train_tool.parquet
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd


def _family(q: str) -> str:
    """和 verl_reward._task_family 一致的粗分类（这里只需保证键存在）。"""
    import re

    t = re.sub(r"<[^>]+>", "", q or "")
    if "*" in t or "×" in t:
        return "big_mul"
    if "/" in t or "÷" in t:
        return "big_div"
    return "unknown"


def _template(df: pd.DataFrame) -> dict:
    """取一条 GSM8K 工具样本当模板（system prompt / tools_kwargs 都要一致）。"""
    row = df.iloc[0].to_dict()
    return row


def _build_musttool_rows(template: dict, items: list[dict], repeat: int) -> list[dict]:
    rows: list[dict] = []
    idx = 0
    for _ in range(repeat):
        for it in items:
            idx += 1
            row = dict(template)
            prompt = [dict(m) for m in template["prompt"]]
            # 最后一条是 user 问题，替换成 musttool 的题目
            prompt[-1] = {"role": "user", "content": it["question"]}
            row["prompt"] = prompt
            gt = it["answer"].split("####")[-1].strip()
            row["reward_model"] = {"style": "rule", "ground_truth": gt}
            info = dict(template.get("extra_info") or {})
            info.update(
                {
                    "question": it["question"],
                    "answer": it["answer"],
                    "dataset": "musttool",
                    "split": "train",
                    "index": idx,
                    "musttool_id": it["id"],
                    "task_family": it["family"],
                }
            )
            row["extra_info"] = info
            rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gsm", default="data/processed/gsm8k_train_tool.parquet")
    ap.add_argument("--math", default="data/processed/math_train_tool.parquet")
    ap.add_argument("--musttool", default="data/datasets/musttool.jsonl")
    ap.add_argument("--musttool-repeat", type=int, default=15)
    ap.add_argument("--out", default="data/processed/mix_train_tool.parquet")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    gsm = pd.read_parquet(args.gsm)
    math = pd.read_parquet(args.math)
    items = [json.loads(l) for l in Path(args.musttool).read_text().splitlines() if l.strip()]

    template = _template(gsm)
    must_rows = _build_musttool_rows(template, items, args.musttool_repeat)
    must = pd.DataFrame(must_rows)

    mix = pd.concat([gsm, math, must], ignore_index=True)

    # 统一 extra_info 的键集合：arrow 按 struct 推断 schema，缺键会直接报错
    def _norm(info):
        info = dict(info or {})
        info.setdefault("question", "")
        info.setdefault("answer", "")
        info.setdefault("dataset", "unknown")
        info.setdefault("split", "train")
        info.setdefault("index", 0)
        info.setdefault("task_family", _family(info.get("question", "")))
        info.setdefault("musttool_id", "")
        return info

    mix["extra_info"] = mix["extra_info"].map(_norm)
    mix = mix.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    mix.to_parquet(args.out, index=False)

    n = len(mix)
    print(f"gsm={len(gsm)} math={len(math)} musttool={len(must)} (repeat={args.musttool_repeat}) -> total={n}")
    print(f"musttool 占比 {len(must)/n*100:.1f}%  -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
