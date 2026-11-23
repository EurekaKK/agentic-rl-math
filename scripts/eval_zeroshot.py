#!/usr/bin/env python3
"""Zero-shot CoT 评测（baseline 0，Day 17）。

两种用法：

1. **云端（真生成）**：
   ``python scripts/eval_zeroshot.py --data /data/gsm8k/test.jsonl --dataset gsm8k \\
        --model /data/models/Qwen3-1.7B --out results/eval/gsm8k_zeroshot.jsonl``

2. **本地（用现成回答）**：把 ``--responses`` 指向一份 jsonl（每行
   ``{"id": ..., "responses": [...]}``），跳过模型和 vLLM，只跑判分和统计：
   ``python scripts/eval_zeroshot.py --data tests/fixtures/gsm8k_sample.jsonl \\
        --responses tests/fixtures/responses_gsm8k.jsonl \\
        --out results/eval/smoke_gsm8k.jsonl``

输出：jsonl 明细 + 一行 summary（直接抄进 PLAN.md 的结果表）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl.config import MAX_RESPONSE_TOKENS, MODEL_ID  # noqa: E402
from agentic_rl.eval.datasets import load_problems  # noqa: E402
from agentic_rl.eval.metrics import Completion, format_summary  # noqa: E402
from agentic_rl.eval.run import evaluate  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="评测集 .jsonl / .parquet")
    parser.add_argument("--dataset", default="gsm8k", choices=["gsm8k", "math"])
    parser.add_argument("--model", default=MODEL_ID, help="模型 ID 或本地权重目录")
    parser.add_argument("--responses", default=None, help="现成回答 jsonl，跳过生成")
    parser.add_argument("--out", default=None, help="明细 jsonl 输出路径")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 条")
    parser.add_argument("--n", type=int, default=1, help="每题采样条数")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    # 单轮生成的 token 上限。默认沿用 config 的 1024（评测与 GRPO rollout 共用同一套），
    # 但纯 CoT 只有一轮，MATH 的长解很容易撞 1024 被截断（2026-11-20 实测 108/500），
    # 复查截断影响时必须能单独放宽。
    parser.add_argument("--max-tokens", type=int, default=MAX_RESPONSE_TOKENS)
    # T4（Turing，cc 7.5）不支持 bf16；默认 auto 在 bf16 不可用时退 fp16。
    # 注意：跨 dtype 的准确率不能直接相减，所以 E2 方差实验要在同一台机器上重复。
    parser.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16"])
    return parser.parse_args()


def load_canned_responses(path: str | Path) -> dict[str, list[Completion]]:
    """读现成回答。每行 ``{"id": ..., "responses": [...]}``。

    每条回答可以是字符串，也可以是 ``{"text": ..., "finish_reason": "length"}``
    ——后者用来在本地复现「被 max_tokens 截断」的情况。
    """
    canned: dict[str, list[Completion]] = {}
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            canned[str(row["id"])] = [
                Completion(text=item) if isinstance(item, str) else Completion(**item)
                for item in row["responses"]
            ]
    return canned


def main() -> int:
    args = parse_args()
    problems = load_problems(args.data, args.dataset, limit=args.limit)

    if args.responses:
        canned = load_canned_responses(args.responses)
        missing = [p.id for p in problems if p.id not in canned]
        if missing:
            print(f"缺少回答的题目 id：{missing[:5]}（共 {len(missing)} 条）", file=sys.stderr)
            return 1

        def generate(prompts):
            return [canned[problem.id] for problem in problems]

        # 读现成回答时不需要真 prompt，占位即可（generate 不读 prompts）。
        prompt_fn = lambda problem: problem.question  # noqa: E731
    else:
        import torch

        dtype = args.dtype
        if dtype == "auto":
            dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
        print(f"[eval] dtype={dtype}", flush=True)

        from transformers import AutoTokenizer

        from agentic_rl.eval.generate import build_prompt, generate_batch

        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

        def prompt_fn(problem):
            return build_prompt(tokenizer, problem.question, problem.dataset)

        def generate(batch_prompts):
            return generate_batch(
                batch_prompts,
                model=args.model,
                n=args.n,
                seed=args.seed,
                max_tokens=args.max_tokens,
                dtype=dtype,
                gpu_memory_utilization=args.gpu_memory_utilization,
            )

    records, summary = evaluate(
        problems, generate, prompt_fn=prompt_fn, out_path=args.out
    )
    name = f"zero-shot CoT ({args.dataset})"
    print(format_summary(name, summary))
    if args.out:
        print(f"明细已写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
