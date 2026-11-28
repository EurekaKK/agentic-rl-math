#!/usr/bin/env python3
"""把一次训练 + 评测的明细汇总成 SUMMARY.md（按家族拆调用率）。

    python3 scripts/colab/summarize_runs.py --run-dir results/grpo_tool_e8c --final-step 100

只读本地 jsonl，不联网。字段名以 `eval_react.py` 的输出为准——**注意是 `num_tool_calls`**，
不是 `tool_calls`（写成后者时 `get()` 会静默返回 0，把调用率误报成 0）。
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib

FAMILIES = ("big_div", "big_mul", "easy", "iterate", "long_sum", "mod_pow")


def load(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def stats(rows: list[dict]) -> dict:
    n = len(rows)
    return {
        "n": n,
        "acc": sum(1 for r in rows if r.get("correct")) / n,
        "calls": sum(r.get("num_tool_calls", 0) for r in rows) / n,
        "callrate": sum(1 for r in rows if r.get("num_tool_calls", 0) > 0) / n,
        "trunc": sum(1 for r in rows if r.get("finish_reason") == "length"),
    }


def family_table(rows: list[dict]) -> str:
    fam = collections.defaultdict(list)
    for row in rows:
        fam[str(row.get("id", "?")).split("-")[0]].append(row)
    lines = ["| 家族 | n | acc | 调用率 |", "|---|---|---|---|"]
    for name in FAMILIES + tuple(sorted(set(fam) - set(FAMILIES))):
        if name not in fam:
            continue
        rs = fam[name]
        lines.append(
            f"| {name} | {len(rs)} | {sum(1 for r in rs if r.get('correct')) / len(rs):.3f} "
            f"| {sum(1 for r in rs if r.get('num_tool_calls', 0) > 0) / len(rs):.2f} |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--final-step", default="?")
    parser.add_argument("--baseline", default=None, help="对照组 jsonl 目录（可选）")
    args = parser.parse_args()

    run_dir = pathlib.Path(args.run_dir)
    cells = {
        "musttool_default": "必须工具集 200（默认 prompt）",
        "gsm8k_full": "GSM8K 全量 1319",
        "math500": "MATH-500",
    }

    lines = [f"# {run_dir.name} 汇总（ckpt = global_step_{args.final_step}）", ""]
    lines += [
        "口径：A100/G4 bf16、`max_tokens=2048`、`max_model_len=8192`、默认 ReAct prompt、4 轮上限。",
        "",
        "| 评测格 | n | acc | 平均调用 | 调用率 | 截断 |",
        "|---|---|---|---|---|---|",
    ]
    loaded: dict[str, list[dict]] = {}
    for name, desc in cells.items():
        path = run_dir / f"{name}.jsonl"
        if not path.exists() or path.stat().st_size == 0:
            lines.append(f"| {desc} | — | 未完成 | — | — | — |")
            continue
        rows = load(path)
        loaded[name] = rows
        s = stats(rows)
        lines.append(
            f"| {desc} | {s['n']} | **{s['acc']:.4f}** | {s['calls']:.2f} "
            f"| {s['callrate']:.2f} | {s['trunc']} |"
        )

    if "musttool_default" in loaded:
        lines += ["", "## 必须工具集：按家族拆", "", family_table(loaded["musttool_default"])]

    baseline = run_dir.parent / "day42"
    if args.baseline:
        baseline = pathlib.Path(args.baseline)
    refs = {
        "base + 默认 prompt（musttool）": baseline / "react_gsm8k_tok2048_day42D_base.jsonl",
        "sel140mix + 默认 prompt（musttool）": baseline
        / "tool_gsm8k_global_step_140_tok2048_day42_ckpt_default_musttool.jsonl",
    }
    ref_lines = []
    for desc, path in refs.items():
        if not path.exists():
            continue
        s = stats(load(path))
        ref_lines.append(
            f"| {desc} | {s['n']} | {s['acc']:.4f} | {s['calls']:.2f} | {s['callrate']:.2f} |"
        )
    if ref_lines:
        lines += [
            "",
            "## 对照（Day 42 同口径）",
            "",
            "| 配置 | n | acc | 平均调用 | 调用率 |",
            "|---|---|---|---|---|",
            *ref_lines,
        ]

    # 只有三格全齐才落 SUMMARY.md：它是「全部做完」的哨兵文件，
    # watchdog / automation 靠它的存在决定要不要继续唤醒。
    # 之前一跑出占位文件就让 watchdog 误判成已完成（2026-11-29 自己踩的）。
    complete = all(name in loaded for name in cells)
    out = run_dir / ("SUMMARY.md" if complete else "SUMMARY.partial.md")
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n[{'完成' if complete else '未完成'} ] 写入 {out.name}")
    return 0 if complete else 3


if __name__ == "__main__":
    raise SystemExit(main())
