#!/usr/bin/env python3
"""拒绝采样：从基座模型采多条回答，保留答对的轨迹，做成 SFT 数据（Day 26）。

在 GPU 机上跑（需要 vLLM）：

    python scripts/build_sft_data.py \
        --data /root/data/processed/gsm8k_train.parquet \
        --model /root/data/models/Qwen3-1.7B \
        --n 4 --limit 800 --out /root/results/sft_gsm8k.jsonl

过滤逻辑在 :func:`agentic_rl.data.sft.rejection_sample`（答对、不截断、去重），
这个脚本只负责把 vLLM 和 parquet 接起来。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl.agent.render import build_render  # noqa: E402
from agentic_rl.data.sft import rejection_sample  # noqa: E402
from agentic_rl.eval.datasets import Problem  # noqa: E402
from agentic_rl.eval.metrics import Completion  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="训练用 parquet（verl 格式）")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n", type=int, default=4, help="每题采样条数")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 条题")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--max-per-problem", type=int, default=2)
    return parser.parse_args()


def load_problems(path: str, limit: int | None) -> list[Problem]:
    """从 verl parquet 读训练题；reward_model.ground_truth 已经是抽取后的答案。"""
    import pyarrow.parquet as pq

    rows = pq.read_table(path).to_pylist()
    if limit is not None:
        rows = rows[:limit]
    problems = []
    for row in rows:
        question = (row.get("prompt") or [{}])[-1].get("content") or row["extra_info"]["question"]
        problems.append(
            Problem(
                id=str(row["extra_info"]["index"]),
                question=question,
                gold=row["reward_model"]["ground_truth"],
                dataset=row["extra_info"].get("dataset", "gsm8k"),
            )
        )
    return problems


def main() -> int:
    args = parse_args()
    problems = load_problems(args.data, args.limit)
    print(f"题目 {len(problems)} 道，每题采 {args.n} 条")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    # 训练数据和评测都不带工具，这里只渲染 system + user
    render = build_render(tokenizer, tools=None, thinking=False)

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=2048,
        gpu_memory_utilization=0.85,
    )
    sampling = SamplingParams(
        n=args.n,
        temperature=args.temperature,
        top_p=0.95,
        max_tokens=args.max_tokens,
    )

    def generate(prompts):
        outputs = llm.generate(list(prompts), sampling)
        return [
            [
                Completion(
                    text=item.text,
                    finish_reason=item.finish_reason,
                    num_tokens=len(item.token_ids),
                )
                for item in out.outputs
            ]
            for out in outputs
        ]

    records = rejection_sample(
        problems,
        render=render,
        generate=generate,
        n=args.n,
        max_per_problem=args.max_per_problem,
        out_path=args.out,
    )
    kept = len(records)
    print(
        f"保留 {kept} 条（{kept / max(1, len(problems)):.2f} 条/题），"
        f"写入 {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
