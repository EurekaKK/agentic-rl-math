#!/usr/bin/env python3
"""校验老师合成的 SFT 轨迹：格式不变量、调用分布、以及与 Qwen3 chat template 的对齐。

    python scripts/validate_sft_data.py data/processed/sft/teacher_*.jsonl \
        --tokenizer checkpoints/models/Qwen3-1.7B-tokenizer --report results/s3_synth/REPORT.md

三件事必须验，少一件 SFT 就可能白跑：

1. **格式不变量**（`validate_trace`）：`<tool_call>` 不能出现在 assistant 的 content 里、
   每个 `tool_calls` 必须有同 id 的 `role: tool` 回包、最后一条必须是带 `\\boxed{}` 的 assistant。
   写错不会报错，只会让 SFT 与 RL 的 token 分布对不上。
2. **分布**：调用次数直方图、`verify`/`no-call` 比例、重复题、答案长度。
   目标配比是 7:3（verify 内部 1 次调用为主，no-call 全部 0 次）。
3. **与 Qwen3 chat template 对齐**：把一条样本按 `tokenizer.apply_chat_template(..., tools=...)`
   渲染出来，确认工具调用渲染成模板认的形态、工具回包落在模板的 tool 段里。
   没把 tokenizer 指进来时这一项跳过并显式说明。
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def load_validator():
    path = REPO / "scripts" / "synth_teacher_traces.py"
    spec = importlib.util.spec_from_file_location("synth_teacher", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.validate_trace


def check_template(records: list[dict], tokenizer_dir: Path) -> tuple[bool, str]:
    """按 Qwen3 的 chat template 渲染一条带工具调用的样本。"""
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return False, "没装 transformers，跳过模板对齐检查"
    if not tokenizer_dir.exists():
        return False, f"tokenizer 目录不存在：{tokenizer_dir}"

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    # 找一条真的调用过工具的样本
    sample = next((r for r in records if any(m.get("tool_calls") for m in r["messages"])), None)
    if sample is None:
        return False, "没有调用过工具的样本，无法检查模板"

    from agentic_rl.tools.python_tool import PYTHON_TOOL_SCHEMA

    messages = [m for m in sample["messages"] if m["role"] != "system"]
    try:
        rendered = tokenizer.apply_chat_template(
            messages,
            tools=[PYTHON_TOOL_SCHEMA],
            tokenize=False,
            add_generation_prompt=False,
        )
    except Exception as exc:  # noqa: BLE001 - 模板不接受这种消息形态就是问题本身
        return False, f"apply_chat_template 抛错：{exc}"

    problems = []
    if "<tool_response>" not in rendered and "<|observation|>" not in rendered:
        problems.append("渲染结果里找不到工具回包标记（模板没把 role:tool 当成工具段）")
    if "<tool_call>" not in rendered:
        problems.append("渲染结果里找不到 <tool_call>（工具调用没进模板）")
    if sample["messages"][-1]["content"].strip()[:20] not in rendered:
        problems.append("最终答案文字没出现在渲染结果里")
    if problems:
        return False, "；".join(problems)
    return True, f"渲染 {len(rendered)} 字符，工具段与工具调用都在（样本 id={sample['id']}）"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--tokenizer", default="checkpoints/models/Qwen3-1.7B-tokenizer")
    parser.add_argument("--report", default=None)
    parser.add_argument("--max-len", type=int, default=None, help="只看长度分布，不裁剪")
    args = parser.parse_args()

    validate_trace = load_validator()
    lines: list[str] = ["# S3 合成数据校验", ""]
    all_records: list[dict] = []
    rows = []

    for pattern in args.inputs:
        for path in sorted(Path().glob(pattern)) if "*" in pattern else [Path(pattern)]:
            if not path.exists():
                continue
            records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            all_records.extend(records)
            bad = []
            for record in records:
                error = validate_trace(record)
                if error:
                    bad.append((record.get("id"), error))
            calls = collections.Counter(record["n_calls"] for record in records)
            modes = collections.Counter(record["mode"] for record in records)
            questions = collections.Counter(record["question"] for record in records)
            lengths = sorted(len(record["messages"][-1]["content"]) for record in records)
            stats_file = path.with_suffix(".stats.json")
            stats = json.loads(stats_file.read_text()) if stats_file.exists() else {}
            rows.append(
                {
                    "file": path.name,
                    "n": len(records),
                    "bad": len(bad),
                    "bad_examples": bad[:3],
                    "calls": dict(sorted(calls.items())),
                    "modes": dict(modes),
                    "dup_questions": sum(1 for q, c in questions.items() if c > 1),
                    "final_len_p50": lengths[len(lengths) // 2] if lengths else 0,
                    "final_len_max": lengths[-1] if lengths else 0,
                    "kept_rate": f"{stats.get('kept', 0)}/{stats.get('requested', 0)}",
                    "tokens": stats.get("tokens", {}),
                }
            )

    lines += ["| 文件 | 条数 | 格式违规 | 调用分布 | 模式 | 重复题 | 答案长度 p50/max | 保留率 |", "|---|---|---|---|---|---|---|---|"]
    for row in rows:
        lines.append(
            f"| {row['file']} | {row['n']} | **{row['bad']}** | {row['calls']} | {row['modes']} "
            f"| {row['dup_questions']} | {row['final_len_p50']}/{row['final_len_max']} | {row['kept_rate']} |"
        )
        if row["bad_examples"]:
            lines.append(f"| ↳ 违规示例 | | {row['bad_examples']} | | | | | |")

    total_tokens = sum(
        row["tokens"].get("prompt", 0) + row["tokens"].get("completion", 0) for row in rows
    )
    lines += ["", f"合计 {len(all_records)} 条，token 用量 {total_tokens / 1e6:.2f}M（约 ¥{total_tokens / 1e6 * 1.6:.0f}）。", ""]

    ok, detail = check_template(all_records, Path(args.tokenizer))
    lines += ["## 与 Qwen3 chat template 的对齐", "", f"- {'✅' if ok else '⚠️'} {detail}", ""]

    # 目标配比检查：verify 里应该有 ≥1 次调用，no-call 必须 0 次
    verify_zero = sum(1 for r in all_records if r["mode"] == "verify" and r["n_calls"] == 0)
    nocall_bad = sum(1 for r in all_records if r["mode"] == "no-call" and r["n_calls"] > 0)
    lines += [
        "## 配比检查",
        "",
        f"- `verify` 模式里 0 次调用的：{verify_zero} 条（应当很少）",
        f"- `no-call` 模式里仍然调用了的：{nocall_bad} 条（必须为 0）",
        "",
    ]

    report = "\n".join(lines) + "\n"
    print(report)
    if args.report:
        target = Path(args.report)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(report)
        print(f"写入 {target}")
    return 0 if all(row["bad"] == 0 for row in rows) and nocall_bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
