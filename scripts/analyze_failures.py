#!/usr/bin/env python3
"""失败模式分析：把评测明细分成可解释的类别，并抽典型例子。

    python scripts/analyze_failures.py results/grpo_tool_e8c/musttool_default.jsonl \
        --out results/analysis/musttool_e8.md

为什么单独做：面试必问「举一个失败的例子，为什么失败」。评测明细里有
`num_tool_calls` / `num_turns` / `finish_reason` / `response`，足够把失败归类成：

| 类别 | 判据 |
|---|---|
| 该调没调 | 家族属于「必须工具」（big_mul/big_div/long_sum/mod_pow/iterate）但 0 次调用且答错 |
| 过度调用 | 家族属于「不必调」（easy）却调了 ≥1 次 |
| 调了仍错 | 调用 ≥1 次且答错（含抄错数、报错未修） |
| 工具报错未修 | response 里出现 `exit_code` 非 0，且最终答错 |
| 格式/截断 | 没有 `\\boxed` 或 finish_reason=length |
| 心算蒙对 | 不必调的家族、0 调用、答对（正常，不算失败） |

字段名注意：**调用次数是 `num_tool_calls`**，不是 `tool_calls`（写错会静默取到 0，
2026-11-30 因此把调用率误报成 0.00）。
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

MUST_TOOL = {"big_div", "big_mul", "long_sum", "mod_pow", "iterate"}
NO_TOOL = {"easy"}


def classify(row: dict) -> str:
    family = str(row.get("id", "")).split("-")[0]
    calls = row.get("num_tool_calls") or 0
    correct = bool(row.get("correct"))
    text = row.get("response") or ""
    if row.get("finish_reason") == "length" or "\\boxed" not in text:
        return "格式/截断"
    if family in MUST_TOOL and calls == 0 and not correct:
        return "该调没调"
    if family in NO_TOOL and calls >= 1:
        return "过度调用"
    failed_tool = any(int(code) != 0 for code in re.findall(r"exit_code=(-?\d+)", text))
    if calls >= 1 and not correct:
        return "工具报错未修" if failed_tool else "调了仍错"
    if calls == 0 and correct and family in NO_TOOL:
        return "心算蒙对"
    if correct:
        return "答对"
    return "其他错误"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--out", default=None)
    parser.add_argument("--examples", type=int, default=2)
    args = parser.parse_args()

    lines: list[str] = []
    for pattern in args.inputs:
        for path in sorted(Path().glob(pattern)) if "*" in pattern else [Path(pattern)]:
            if not path.exists():
                continue
            rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
            if not rows:
                continue
            buckets: dict[str, list[dict]] = collections.defaultdict(list)
            for row in rows:
                buckets[classify(row)].append(row)
            total = len(rows)
            acc = sum(1 for r in rows if r.get("correct")) / total
            calls = sum(r.get("num_tool_calls", 0) for r in rows) / total
            lines.append(f"## {path.name}（n={total}，acc={acc:.3f}，平均调用 {calls:.2f}）")
            lines.append("")
            lines.append("| 类别 | 条数 | 占比 |")
            lines.append("|---|---|---|")
            for name, items in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
                lines.append(f"| {name} | {len(items)} | {len(items)/total:.1%} |")
            lines.append("")
            for name in ("该调没调", "过度调用", "工具报错未修", "调了仍错", "格式/截断"):
                for row in buckets.get(name, [])[: args.examples]:
                    question = (row.get("question") or "")[:120].replace("\n", " ")
                    snippet = (row.get("response") or "")[-220:].replace("\n", " ")
                    lines.append(f"**{name}** · id={row.get('id')} · gold={row.get('gold')} · "
                                 f"calls={row.get('num_tool_calls')} · turns={row.get('num_turns')}")
                    lines.append(f"- 题目：{question}")
                    lines.append(f"- 结尾：…{snippet}")
                    lines.append("")
            lines.append("")

    report = "\n".join(lines)
    print(report)
    if args.out:
        target = Path(args.out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(report)
        print(f"写入 {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
