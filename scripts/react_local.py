#!/usr/bin/env python3
"""本地跑 ReAct Agent（Day 19）：Qwen2.5-0.5B-Instruct + MPS，看轨迹不看准确率。

    .venv/bin/python scripts/react_local.py --data tests/fixtures/gsm8k_sample.jsonl --limit 3

每道题打印轮数、工具调用、thought/code/observation，最后一行给个粗略汇总。
准确率没有统计意义（3 道题、0.5B、greedy），云上 Qwen3-1.7B 的 baseline 是 Day 20 的事。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl.agent.react import AgentResult, run_react  # noqa: E402
from agentic_rl.eval.datasets import Problem, load_problems  # noqa: E402
from agentic_rl.rewards.answer import (  # noqa: E402
    equivalent,
    extract_gsm8k_answer,
    extract_last_boxed,
)

DEFAULT_MODEL = "checkpoints/models/Qwen2.5-0.5B-Instruct"

EXTRACTORS = {"gsm8k": extract_gsm8k_answer, "math": extract_last_boxed}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="tests/fixtures/gsm8k_sample.jsonl")
    parser.add_argument("--dataset", default="gsm8k", choices=sorted(EXTRACTORS))
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    parser.add_argument("--max-turns", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy，调试用")
    parser.add_argument("--out", default=None, help="把轨迹写成 jsonl")
    parser.add_argument("--quiet", action="store_true", help="只打印汇总")
    return parser.parse_args()


def load_chat(model_path: str, device: str, max_new_tokens: int, temperature: float):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16)
    model.to(device)
    model.eval()

    def chat(messages) -> str:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
        }
        if temperature > 0:
            kwargs.update(do_sample=True, temperature=temperature, top_p=0.8)
        with torch.no_grad():
            output = model.generate(**inputs, **kwargs)
        generated = output[0, inputs["input_ids"].shape[1] :]
        return tokenizer.decode(generated, skip_special_tokens=True).strip()

    return chat


def print_trajectory(index: int, problem: Problem, result: AgentResult) -> None:
    correct = equivalent(result.final_answer, problem.gold)
    print(f"\n## {index}. {'✓' if correct else '✗'} answer={result.final_answer!r} gold={problem.gold!r}")
    print(f"   题目: {problem.question[:100]}")
    for turn, step in enumerate(result.steps, start=1):
        code = step.code.strip().splitlines()
        print(f"   [第 {turn} 轮] thought: {step.thought[:80]!r}")
        print(f"              code: {code[0][:80]!r}{' ...' if len(code) > 1 else ''}")
        observation = step.observation.splitlines()
        print(f"              obs:  {observation[1]} | {' / '.join(l for l in observation[2:6] if l)[:100]}")
    print(f"   -> turns={result.num_turns} calls={result.num_tool_calls} error={result.error}")


def main() -> None:
    args = parse_args()
    problems = load_problems(args.data)[: args.limit]
    chat = load_chat(args.model, args.device, args.max_new_tokens, args.temperature)
    extractor = EXTRACTORS[args.dataset]

    records = []
    correct = 0
    started = time.monotonic()
    for index, problem in enumerate(problems, start=1):
        result = run_react(
            problem.question,
            chat=chat,
            max_turns=args.max_turns,
            answer_extractor=extractor,
        )
        is_correct = equivalent(result.final_answer, problem.gold)
        correct += is_correct
        if not args.quiet:
            print_trajectory(index, problem, result)
        records.append(
            {
                "id": problem.id,
                "question": problem.question,
                "gold": problem.gold,
                "final_answer": result.final_answer,
                "correct": is_correct,
                "num_turns": result.num_turns,
                "num_tool_calls": result.num_tool_calls,
                "error": result.error,
                "last_response": result.last_response,
                "steps": [
                    {"thought": s.thought, "code": s.code, "observation": s.observation}
                    for s in result.steps
                ],
            }
        )

    elapsed = time.monotonic() - started
    tool_calls = sum(r["num_tool_calls"] for r in records)
    print(
        f"\nreact agent: n={len(records)} acc={correct / len(records):.1%} "
        f"tool_calls={tool_calls / len(records):.2f} turns={sum(r['num_turns'] for r in records) / len(records):.2f} "
        f"errors={sum(1 for r in records if r['error'])} wall={elapsed:.0f}s"
    )

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n")
        print(f"轨迹写入 {out}")


if __name__ == "__main__":
    main()
