#!/usr/bin/env python3
"""量工具版 prompt 和 observation 的 token 预算（Day 31 补充）。

训练的 ``data.max_prompt_length=768`` + ``filter_overlong_prompts=true``：超长的样本会被
**静默丢掉**，看起来像「数据少了」而不是报错。工具版 prompt 多了 tools schema，值得先量一遍。

    .venv/bin/python scripts/check_prompt_budget.py \
        --tokenizer checkpoints/models/Qwen3-1.7B-tokenizer \
        --data data/processed/gsm8k_train.parquet --limit 200

渲染走 ``build_render``，和 baseline 1 评测完全同一条路径（tools= + enable_thinking=False）。
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl.agent.parse import format_observation  # noqa: E402
from agentic_rl.agent.render import build_render  # noqa: E402
from agentic_rl.prompts import REACT_TOOL_SYSTEM_PROMPT  # noqa: E402
from agentic_rl.sandbox.python_exec import ExecResult  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", required=True, help="模型目录或 HF ID（只要 tokenizer）")
    parser.add_argument("--data", default="data/processed/gsm8k_train.parquet")
    parser.add_argument("--limit", type=int, default=200, help="0 表示全量")
    parser.add_argument("--max-prompt", type=int, default=768, help="data.max_prompt_length")
    return parser.parse_args()


def load_questions(path: Path, limit: int) -> list[str]:
    table = pq.read_table(path)
    if limit:
        table = table.slice(0, limit)
    rows = table.to_pylist()
    questions = []
    for row in rows:
        for message in row.get("prompt") or []:
            if message.get("role") == "user":
                questions.append(message["content"])
                break
    return questions


def main() -> int:
    args = parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    render = build_render(tokenizer, thinking=False)

    questions = load_questions(Path(args.data), args.limit)
    if not questions:
        print(f"!! {args.data} 里没读到 user 消息")
        return 1

    lengths = [
        len(tokenizer(render([{"role": "system", "content": REACT_TOOL_SYSTEM_PROMPT},
                              {"role": "user", "content": question}])).input_ids)
        for question in questions
    ]
    lengths.sort()
    over = [value for value in lengths if value > args.max_prompt]
    print(f"样本 {len(lengths)} 条，max_prompt_length={args.max_prompt}")
    print(
        f"prompt tokens: min {lengths[0]}  p50 {int(statistics.median(lengths))}  "
        f"p95 {lengths[int(len(lengths) * 0.95)]}  max {lengths[-1]}"
    )
    if over:
        print(f"!! {len(over)} 条超过预算（会被 filter_overlong_prompts 丢掉），最大 {over[-1]}")
        print(f"   把这些数据救回来需要 max_prompt_length ≥ {over[-1] + 16}")
    else:
        print("ok: 全部在预算内")

    # observation 的预算：训练里 max_tool_response_length=400 token
    samples = {
        "标量输出": ExecResult(stdout="220000.0\n", stderr="", exit_code=0, timed_out=False, duration_s=0.12),
        "报错": ExecResult(
            stdout="",
            stderr="Traceback (most recent call last):\n  File \"<stdin>\", line 1, in <module>\n"
            "ZeroDivisionError: division by zero\n",
            exit_code=1,
            timed_out=False,
            duration_s=0.08,
        ),
        "中等输出": ExecResult(
            stdout="\n".join(f"step {i}: value={i * 1.5:.2f}" for i in range(20)),
            stderr="",
            exit_code=0,
            timed_out=False,
            duration_s=0.2,
        ),
    }
    print("\nobservation tokens（max_tool_response_length=400）:")
    for name, result in samples.items():
        count = len(tokenizer(format_observation(result)).input_ids)
        print(f"  {name}: {count}")
    return 1 if over else 0


if __name__ == "__main__":
    raise SystemExit(main())
