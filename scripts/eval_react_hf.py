#!/usr/bin/env python3
"""纯 PyTorch / Transformers 批量多轮 ReAct 评测脚本（不依赖 vLLM）。

复用 ``agentic_rl.eval.react_eval.evaluate_react``、``PYTHON_TOOL``、``TOOL_PROMPT_VARIANTS``
与 ``grade``，评测逻辑和输出 jsonl 格式与 ``scripts/eval_react.py`` 完全一致。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl.agent.render import PYTHON_TOOL, build_render  # noqa: E402
from agentic_rl.config import ENABLE_THINKING, MAX_RESPONSE_TOKENS  # noqa: E402
from agentic_rl.eval.datasets import load_problems  # noqa: E402
from agentic_rl.eval.metrics import Completion, format_summary  # noqa: E402
from agentic_rl.eval.react_eval import evaluate_react  # noqa: E402
from agentic_rl.prompts import TOOL_PROMPT_VARIANTS  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--dataset", default="gsm8k", choices=["gsm8k", "math"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=MAX_RESPONSE_TOKENS)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--prompt-variant", default="cot_first", choices=sorted(TOOL_PROMPT_VARIANTS))
    ap.add_argument("--out", default=None)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    problems = load_problems(args.data, args.dataset, limit=args.limit)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    print(f"[eval_hf] model={args.model} dtype={dtype} bs={args.batch_size} n={len(problems)}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, attn_implementation="sdpa", trust_remote_code=True
    ).to("cuda")
    model.eval()

    render = build_render(tokenizer, tools=PYTHON_TOOL, thinking=ENABLE_THINKING)

    def generate(prompts: list[str]) -> list[Completion]:
        outputs: list[Completion] = []
        for start in range(0, len(prompts), args.batch_size):
            chunk = prompts[start : start + args.batch_size]
            enc = tokenizer(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=args.max_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )
            for i in range(len(chunk)):
                new_ids = gen[i, in_len:].tolist()
                eos = tokenizer.eos_token_id
                hit_eos = eos is not None and eos in new_ids
                if hit_eos:
                    new_ids = new_ids[: new_ids.index(eos)]
                text = tokenizer.decode(new_ids, skip_special_tokens=True)
                reason = "stop" if hit_eos or len(new_ids) < args.max_tokens else "length"
                outputs.append(Completion(text=text, finish_reason=reason))
        return outputs

    _, summary = evaluate_react(
        problems,
        render=render,
        generate=generate,
        max_turns=args.max_turns,
        system_prompt=TOOL_PROMPT_VARIANTS[args.prompt_variant],
        out_path=args.out,
    )
    tag = f" [{args.prompt_variant}]" if args.prompt_variant != "default" else ""
    print(format_summary(f"react agent ({args.dataset}){tag}", summary), flush=True)
    if args.out:
        print(f"明细已写入 {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
