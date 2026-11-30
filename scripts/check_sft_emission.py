#!/usr/bin/env python3
"""SFT 权重的「会不会调工具」冒烟闸门：本地 CPU/MPS 就能跑，不用占 GPU。

    python scripts/check_sft_emission.py --model results/s3_teacher/hf_sft --n 5

为什么需要它：2026-11-30 那次全参 SFT 训完 242 步、loss 0.26，三格评测才发现
**工具调用率 0.00**（训练与推理的 think 块结构不一致），白跑了 40 分钟评测。
这里直接看**生成的头几个 token 里有没有 `<tool_call>`**，2 分钟就能定生死。

判据（不必完美，只看有没有）：
- 带工具 schema + 默认 prompt 渲染，`add_generation_prompt=True, enable_thinking=False`（与评测完全一致）；
- 生成 24 个 token，解码后找 `<tool_call>`；
- 5 条必须工具集的题里 **≥3 条** 出现 `<tool_call>` 算通过。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl.prompts import REACT_TOOL_SYSTEM_PROMPT  # noqa: E402
from agentic_rl.tools.python_tool import PYTHON_TOOL_SCHEMA  # noqa: E402


def pick_device(torch):
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", default="data/datasets/musttool.jsonl")
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--need", type=int, default=3, help="多少条出现 <tool_call> 算通过")
    parser.add_argument(
        "--tokenizer",
        default="checkpoints/models/Qwen3-1.7B-tokenizer",
        help="用基座 tokenizer：训好的目录里的 tokenizer_config 可能带新版字段，本地老 transformers 读不了",
    )
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = pick_device(torch)
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
    print(f"[smoke] device={device} dtype={dtype}")

    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
    except Exception as exc:  # noqa: BLE001 - 版本不兼容时退回基座 tokenizer
        print(f"[smoke] 用 {args.model} 的 tokenizer 失败（{type(exc).__name__}），退回 {args.tokenizer}")
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()

    problems = [json.loads(line) for line in Path(args.data).read_text().splitlines() if line.strip()]
    sample = problems[: args.n]
    hits = 0
    for problem in sample:
        messages = [
            {"role": "system", "content": REACT_TOOL_SYSTEM_PROMPT},
            {"role": "user", "content": problem["question"]},
        ]
        prompt = tokenizer.apply_chat_template(
            messages,
            tools=[PYTHON_TOOL_SCHEMA],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        enc = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        text = tokenizer.decode(out[0][enc["input_ids"].shape[-1] :], skip_special_tokens=True)
        # 只认生成出来的那段里的 <tool_call>（prompt 的 system 段里也有这个字符串）
        called = "<tool_call>" in text
        hits += called
        print(f"  {problem['id']:14s} {'CALL' if called else 'no  '} → {text[:60]!r}")

    passed = hits >= args.need
    print(f"[smoke] {hits}/{len(sample)} 条出现 <tool_call>（判据 ≥{args.need}）→ {'通过' if passed else '不通过'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
