#!/usr/bin/env python3
"""ReAct Agent 评测（baseline 1，Day 20）。

多轮工具调用，按轮批量生成（vLLM），和 baseline 0 用同一套判分和统计：

    python scripts/eval_react.py \
        --data /root/data/datasets/gsm8k_test.parquet --dataset gsm8k \
        --model /root/data/models/Qwen3-1.7B --limit 50 \
        --out /root/results/react_gsm8k.jsonl

本地只跑循环逻辑（无 GPU）时用 ``scripts/react_local.py``；这个脚本是云端真评测。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl.agent.render import PYTHON_TOOL, build_render  # noqa: E402
from agentic_rl.config import (  # noqa: E402
    ENABLE_THINKING,
    MAX_RESPONSE_TOKENS,
    TEMPERATURE,
)
from agentic_rl.eval.datasets import load_problems  # noqa: E402
from agentic_rl.eval.generate import generate_batch  # noqa: E402
from agentic_rl.eval.metrics import format_summary  # noqa: E402
from agentic_rl.eval.react_eval import evaluate_react  # noqa: E402
from agentic_rl.prompts import TOOL_PROMPT_VARIANTS  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="评测集 .jsonl / .parquet")
    parser.add_argument("--dataset", default="gsm8k", choices=["gsm8k", "math"])
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B", help="模型 ID 或本地权重目录")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 条")
    parser.add_argument("--max-turns", type=int, default=4, help="模型调用轮数上限")
    parser.add_argument("--max-tokens", type=int, default=MAX_RESPONSE_TOKENS, help="单轮生成上限")
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--out", default=None, help="明细 jsonl 输出路径")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    # 4096 不够：多轮工具调用下 obs 会累积，实测有一条 prompt 到 4097 token，
    # vLLM 直接抛 VLLMValidationError 把整个评测打挂（2026-11-20，500 条里写到 462 条就崩）。
    # 训练端用的是 4352，这里留足余量；仍可用 --max-model-len 覆盖。
    parser.add_argument("--max-model-len", type=int, default=8192)
    # T4 这类 Turing 卡不支持原生 bf16，vLLM 会直接报错。默认 auto：
    # 支持 bf16 就用 bf16，否则退 fp16。日志里会打印实际 dtype，
    # 因为**跨硬件/跨 dtype 的数字不能直接相减**（E2 方差实验必须在同一台机器上重复）。
    parser.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16"])
    # S1.5：只改 system prompt 的消融开关（default / plan_first / selective）
    parser.add_argument("--prompt-variant", default="default", choices=sorted(TOOL_PROMPT_VARIANTS))
    # S1.7：不往 chat template 传 tools=（schema 消失），但系统提示词和解析/执行链路不变。
    # 用来把「schema 在场」和「提示词文字」拆成两个自变量——S1.6 里 MATH 还剩 7 点损耗，
    # 4096 token 也救不回来，怀疑就是 schema 把模型推进了另一种分布。
    parser.add_argument("--no-tool-schema", action="store_true", help="不注入工具 schema（仍可凭文本标签调用）")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    problems = load_problems(args.data, args.dataset, limit=args.limit)

    from transformers import AutoTokenizer

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    # 工具 schema 走模板的 tools=，而不是写在 system prompt 正文里（Day 20 实测）
    render = build_render(
        tokenizer,
        tools=None if args.no_tool_schema else PYTHON_TOOL,
        thinking=ENABLE_THINKING,
    )

    import torch

    dtype = args.dtype
    if dtype == "auto":
        # 2026-11-26：torch 2.11 在 T4（sm_75）上 `is_bf16_supported()` 返回 True，
        # vLLM 拿到 bfloat16 后直接「Bfloat16 is only supported on GPUs with compute
        # capability of at least 8.0」报错退出（Day 42 实测）。语算能力是硬条件，先查它。
        caps = torch.cuda.get_device_capability(0)
        dtype = "bfloat16" if caps[0] >= 8 and torch.cuda.is_bf16_supported() else "float16"
    print(
        f"[eval] dtype={dtype} sm_{''.join(map(str, torch.cuda.get_device_capability(0)))}"
        f" bf16_supported={torch.cuda.is_bf16_supported()}",
        flush=True,
    )

    from vllm import LLM

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    # 跨轮复用同一个 vLLM 引擎：否則第 2 轮再调 generate_batch(llm=None) 会起第二个 EngineCore 抢占 85% 显存直接崩掉
    llm = LLM(
        model=args.model,
        dtype=dtype,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
    )

    def generate(prompts):
        # generate_batch 返回的是「每个 prompt 的 n 条」，ReAct 每轮只要 1 条
        batched = generate_batch(
            prompts,
            model=args.model,
            llm=llm,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )
        return [samples[0] for samples in batched]

    records, summary = evaluate_react(
        problems,
        render=render,
        generate=generate,
        max_turns=args.max_turns,
        system_prompt=TOOL_PROMPT_VARIANTS[args.prompt_variant],
        out_path=args.out,
    )
    label = f"react agent ({args.dataset})"
    if args.prompt_variant != "default":
        label += f" [{args.prompt_variant}]"
    if args.no_tool_schema:
        label += " [no-schema]"
    print(format_summary(label, summary))
    if args.out:
        print(f"明细已写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
