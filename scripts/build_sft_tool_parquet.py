#!/usr/bin/env python3
"""把老师合成的 ReAct 轨迹组装成 verl `sft_trainer` 能吃的 parquet。

    python scripts/build_sft_tool_parquet.py \
        --in data/processed/sft/teacher_gsm8k.jsonl data/processed/sft/teacher_math.jsonl \
        --out-dir data/processed/sft --prefix sft_tool_coldstart --max-len 3072 --val-ratio 0.05

为什么要单独一步：`messages` 里的 assistant 有的带 `tool_calls`、有的不带，
**不同行键集合不一致时 pyarrow 会报 `Could not convert ...` 这种看不懂的错**
（Day 41 用 verl parquet 时踩过）。所以这里给 arrow 显式 schema，缺的键补 null。

产出的列：

| 列 | 说明 |
|---|---|
| `messages` | `[{"role","content","tool_calls","tool_call_id"}]`，verl 的 `data.messages_key` |
| ~~`tools`~~ | **不需要**：我们的 trainer `scripts/sft_tool.py` 自己注入 `PYTHON_TOOL_SCHEMA`。
  （如果将来改用 verl 的 sft_trainer，再加 `tools_key=tools` 这一列） |
| `id`/`dataset`/`gold`/`mode`/`n_calls` | 记账用，训练不读 |

loss mask 由 verl 的 SFT dataset 负责（只对 assistant 段算 loss）；本脚本只保证
**消息形态**和**长度**能进去，并在本地用 Qwen3 tokenizer 复算一遍长度，超长的直接丢。

云端还要确认一件事：`data.tools_key=tools` 这个配置项在你装的 verl 版本里存在
（0.9.x 有）。如果不存在，退路是把工具说明写进 system prompt、把 `role: tool` 换成
`role: user` —— 但那样 SFT 与 RL 的 token 分布就不一致了，只能当最后手段。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl.prompts import REACT_TOOL_SYSTEM_PROMPT  # noqa: E402
from agentic_rl.tools.python_tool import PYTHON_TOOL_SCHEMA  # noqa: E402

def import_pyarrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:  # pragma: no cover - 本地 .venv 有 pyarrow
        raise SystemExit("需要 pyarrow：uv pip install pyarrow")
    return pa, pq


# 调用轮的 assistant 内容补上空的 think 块。
#
# 为什么：Qwen3 的 chat template 只给**最后一条** assistant 消息自动加
# `<think>\n\n</think>\n\n`，中间的调用轮不会加；而评测/RL 生成时（add_generation_prompt=True）
# 一定会在 assistant 之后预填这个块。于是训练里「`assistant\n` 之后直接 `<tool_call>`」与
# 推理时「`</think>` 之后接着写」对不上 —— 2026-11-30 的全参 SFT 就是这么翻的：
# 三格评测工具调用率全 0.00，2 万步的模型学会了一律直接作答。
# 注意中间那个空格：Qwen3 模板对「非最后一条 assistant」只在 reasoning_content
# **非空**时才渲染 think 块；空的会被当成没有思考、直接连 <tool_call>。
# 模板取 reasoning_content 的方式是 `<think>` 与 `</think>` 之间的文字再 lstrip('\n')，
# 所以放一个空格就能让这个分支成立。
THINK_PRELUDE = "<think>\n \n</think>\n\n"


def normalize_message(message: dict) -> dict:
    """把一条消息补齐成固定键集合，缺的置 None；调用轮补空 think 块。"""
    tool_calls = message.get("tool_calls") or None
    if tool_calls:
        tool_calls = [
            {
                "id": call.get("id", ""),
                "type": call.get("type", "function"),
                "function": {
                    "name": call.get("function", {}).get("name", ""),
                    "arguments": call.get("function", {}).get("arguments", "{}"),
                },
            }
            for call in tool_calls
        ]
    content = message.get("content") or ""
    if tool_calls and not content.strip():
        # 只在调用轮补；结局轮由模板自己加，重复补会出现两个 think 块
        content = THINK_PRELUDE
    return {
        "role": message["role"],
        "content": content,
        "tool_calls": tool_calls,
        "tool_call_id": message.get("tool_call_id"),
    }


def token_length(tokenizer, messages: list[dict], tools) -> int:
    rendered = tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=False
    )
    return len(tokenizer(rendered, add_special_tokens=False)["input_ids"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="inputs", nargs="+", required=True)
    parser.add_argument("--out-dir", default="data/processed/sft")
    parser.add_argument("--prefix", default="sft_tool_coldstart")
    parser.add_argument("--max-len", type=int, default=3072)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument(
        "--nocall-ratio", type=float, default=0.15,
        help="「全程不调工具」样本占比上限。太高会把「无脑全调」治成「无脑不调」——"
             "2026-11-30 第一次 SFT 就是这样翻的（31% 负样本 + 222 步，模型学会一律直答）",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--tokenizer", default="checkpoints/models/Qwen3-1.7B-tokenizer"
    )
    parser.add_argument("--report", default=None)
    parser.add_argument(
        "--system-prompt",
        default=REACT_TOOL_SYSTEM_PROMPT,
        help="替换老师的 system 提示。**必须和 RL 训练时一致**，否则 SFT 与 RL 的上下文分布对不上",
    )
    args = parser.parse_args()

    pa, pq = import_pyarrow()
    records: list[dict] = []
    for pattern in args.inputs:
        paths = sorted(Path().glob(pattern)) if "*" in pattern else [Path(pattern)]
        for path in paths:
            if not path.exists():
                print(f"跳过不存在的 {path}", file=sys.stderr)
                continue
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            print(f"{path.name}: {len(rows)} 条")
            records.extend(rows)

    if not records:
        raise SystemExit("没有读到任何轨迹")

    tokenizer = None
    tokenizer_path = Path(args.tokenizer)
    if tokenizer_path.exists():
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path))
    else:
        print(f"!! 没有 tokenizer（{tokenizer_path}），跳过长度过滤", file=sys.stderr)

    tools = [PYTHON_TOOL_SCHEMA]
    kept: list[dict] = []
    dropped_len = 0
    lengths: list[int] = []
    for record in records:
        messages = [normalize_message(m) for m in record["messages"]]
        # 老师的 system 里有 verify/no-call 这类「本次任务指令」，学生不该继承；
        # 换成 RL 训练用的那一段，保证 SFT 与 RL 的 system 完全一致。
        if messages[0]["role"] == "system":
            messages[0]["content"] = args.system_prompt
        else:
            messages.insert(0, {"role": "system", "content": args.system_prompt,
                                "tool_calls": None, "tool_call_id": None})
        if tokenizer is not None:
            length = token_length(tokenizer, messages, tools)
            if length > args.max_len:
                dropped_len += 1
                continue
            lengths.append(length)
        kept.append({"messages": messages, "meta": record})

    # 限制 no-call 占比：调用样本全留，负样本只留一部分
    if args.nocall_ratio is not None:
        rng = random.Random(args.seed)
        calls = [row for row in kept if row["meta"].get("n_calls", 0) > 0]
        quiet = [row for row in kept if row["meta"].get("n_calls", 0) == 0]
        allow_quiet = int(len(calls) * args.nocall_ratio / max(1e-9, 1 - args.nocall_ratio))
        if len(quiet) > allow_quiet:
            rng.shuffle(quiet)
            quiet = quiet[:allow_quiet]
        print(f"no-call 上限 {args.nocall_ratio:.0%}：保留调用样本 {len(calls)}，负样本 {len(quiet)}")
        kept = calls + quiet

    random.Random(args.seed).shuffle(kept)
    val_size = max(1, int(len(kept) * args.val_ratio)) if args.val_ratio > 0 else 0
    splits = {"train": kept[val_size:], "val": kept[:val_size]}

    tool_call_struct = pa.struct(
        [
            ("id", pa.string()),
            ("type", pa.string()),
            ("function", pa.struct([("name", pa.string()), ("arguments", pa.string())])),
        ]
    )
    message_struct = pa.struct(
        [
            ("role", pa.string()),
            ("content", pa.string()),
            ("tool_calls", pa.list_(tool_call_struct)),
            ("tool_call_id", pa.string()),
        ]
    )
    schema = pa.schema(
        [
            ("messages", pa.list_(message_struct)),
            ("id", pa.string()),
            ("dataset", pa.string()),
            ("gold", pa.string()),
            ("mode", pa.string()),
            ("n_calls", pa.int32()),
        ]
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    for name, rows in splits.items():
        if not rows:
            continue
        table = pa.Table.from_pylist(
            [
                {
                    "messages": row["messages"],
                    "id": str(row["meta"].get("id", "")),
                    "dataset": row["meta"].get("dataset", ""),
                    "gold": row["meta"].get("gold", ""),
                    "mode": row["meta"].get("mode", ""),
                    "n_calls": int(row["meta"].get("n_calls", 0)),
                }
                for row in rows
            ],
            schema=schema,
        )
        path = out_dir / f"{args.prefix}_{name}.parquet"
        pq.write_table(table, path)
        written[name] = (path, len(rows))
        print(f"写出 {path}：{len(rows)} 条")

    stats = {
        "input_records": len(records),
        "kept": len(kept),
        "dropped_too_long": dropped_len,
        "max_len": args.max_len,
        "token_len": {
            "p50": sorted(lengths)[len(lengths) // 2] if lengths else None,
            "p95": sorted(lengths)[int(len(lengths) * 0.95)] if lengths else None,
            "max": max(lengths) if lengths else None,
        },
        "splits": {name: count for name, (_, count) in written.items()},
        "call_hist": {},
    }
    for row in kept:
        calls = str(row["meta"].get("n_calls", 0))
        stats["call_hist"][calls] = stats["call_hist"].get(calls, 0) + 1

    report = Path(args.report or out_dir / f"{args.prefix}_build_stats.json")
    report.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
