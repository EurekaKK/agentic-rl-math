#!/usr/bin/env python3
"""GRPO 零方差组 / 探索死锁探针（上机跑 E-cost 前 30 秒自检）。

为什么要跑它：
    GRPO 的组内 advantage = (r_i - mean) / std。如果某道 easy 题在 G=8 次采样里
    8/8 全都调了工具且全答对，8 条 reward 完全一样 → std=0 → advantage 恒为 0。
    此时无论惩罚 w 或调用成本 δ 设多大，GRPO 都产生不了「不调工具」的梯度。

用法（云端 48G 卡，30 秒出结果）：
    PATH=/root/autodl-tmp/venv/bin:$PATH /root/autodl-tmp/venv/bin/python scripts/probe_zero_var.py \
        --model /root/autodl-tmp/data/models/e8_step100 \
        --data /root/autodl-tmp/data/datasets/musttool.jsonl \
        --prompt-variant default \
        --temps 0.7:0.8,1.0:1.0,1.15:1.0 \
        --n 8 --easy-limit 20 --hard-per-family 4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl.agent.parse import parse_tool_call  # noqa: E402
from agentic_rl.agent.render import PYTHON_TOOL, build_render  # noqa: E402
from agentic_rl.config import ENABLE_THINKING  # noqa: E402
from agentic_rl.prompts import TOOL_PROMPT_VARIANTS  # noqa: E402


@dataclass(frozen=True)
class GroupStats:
    family: str
    n_problems: int
    group_size: int
    call_rate: float
    all_call_ratio: float
    all_nocall_ratio: float
    mixed_ratio: float


def select_probe_items(
    items: Sequence[dict],
    *,
    easy_limit: int = 20,
    hard_per_family: int = 4,
) -> list[dict]:
    """按家族分层抽样：保留足够的 easy 题查死锁，同时附带难题查调用底线。"""
    by_family: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_family[str(it.get("family", "unknown"))].append(it)

    selected: list[dict] = []
    if "easy" in by_family:
        selected.extend(by_family["easy"][:easy_limit])
    for fam in sorted(by_family):
        if fam == "easy":
            continue
        selected.extend(by_family[fam][:hard_per_family])
    return selected


def has_tool_call_output(text: str) -> bool:
    """用与评测完全一致的解析器判断单条输出是否发起了工具调用。"""
    return parse_tool_call(text) is not None


def summarize_call_groups(
    families: Sequence[str],
    grouped_outputs: Sequence[Sequence[str]],
) -> list[GroupStats]:
    """统计各家族在 G 次采样下的调用率与零方差组（全调 / 全不调 / 混合组）占比。"""
    if len(families) != len(grouped_outputs):
        raise ValueError(f"families 长度 ({len(families)}) 与 grouped_outputs ({len(grouped_outputs)}) 不一致")

    buckets: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for fam, outputs in zip(families, grouped_outputs):
        g = len(outputs)
        if g == 0:
            raise ValueError(f"家族 {fam} 出现空采样组")
        n_calls = sum(1 for out in outputs if has_tool_call_output(out))
        buckets[fam].append((n_calls, g))

    def _stats(name: str, pairs: list[tuple[int, int]]) -> GroupStats:
        n_prob = len(pairs)
        g = pairs[0][1]
        total_samples = sum(size for _, size in pairs)
        total_calls = sum(cnt for cnt, _ in pairs)
        all_call = sum(1 for cnt, size in pairs if cnt == size)
        all_nocall = sum(1 for cnt, _ in pairs if cnt == 0)
        mixed = n_prob - all_call - all_nocall
        return GroupStats(
            family=name,
            n_problems=n_prob,
            group_size=g,
            call_rate=total_calls / total_samples,
            all_call_ratio=all_call / n_prob,
            all_nocall_ratio=all_nocall / n_prob,
            mixed_ratio=mixed / n_prob,
        )

    out: list[GroupStats] = []
    if "easy" in buckets:
        out.append(_stats("easy", buckets["easy"]))
    hard_pairs = [p for fam, ps in buckets.items() if fam != "easy" for p in ps]
    if hard_pairs:
        out.append(_stats("hard(all)", hard_pairs))
    for fam in sorted(buckets):
        if fam != "easy":
            out.append(_stats(fam, buckets[fam]))
    return out


def parse_temp_grid(spec: str) -> list[tuple[float, float]]:
    """解析 '0.7:0.8,1.0:1.0' 为 [(temperature, top_p), ...]。"""
    grid: list[tuple[float, float]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            t_s, p_s = part.split(":", 1)
            grid.append((float(t_s), float(p_s)))
        else:
            grid.append((float(part), 1.0))
    if not grid:
        raise ValueError(f"空的温度网格：{spec!r}")
    return grid


def format_report(label: str, stats: Sequence[GroupStats]) -> str:
    lines = [
        f"=== {label} ===",
        f"{'family':<12} {'n':>3} {'call_rate':>9} {'all_call(死锁)':>14} {'all_nocall':>11} {'mixed(有梯度)':>13}",
    ]
    easy_row = None
    for st in stats:
        if st.family == "easy":
            easy_row = st
        lines.append(
            f"{st.family:<12} {st.n_problems:>3d} {st.call_rate:>8.1%} "
            f"{st.all_call_ratio:>13.1%} {st.all_nocall_ratio:>10.1%} {st.mixed_ratio:>12.1%}"
        )
    if easy_row is not None:
        if easy_row.mixed_ratio < 0.20 and easy_row.all_call_ratio > 0.70:
            lines.append(
                f"  ⚠️ 诊断：easy 混合组仅 {easy_row.mixed_ratio:.1%}（全调死锁 {easy_row.all_call_ratio:.1%}）"
                " → GRPO 几乎无选择性梯度！建议提高温度或换 base / cot_first 起点。"
            )
        else:
            lines.append(
                f"  ✅ 诊断：easy 混合组 {easy_row.mixed_ratio:.1%}，具备有效对比样本，可启动 E-cost。"
            )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="HF 模型目录或名称")
    ap.add_argument("--data", default="data/datasets/musttool.jsonl", help="musttool.jsonl 路径")
    ap.add_argument("--prompt-variant", default="default", choices=sorted(TOOL_PROMPT_VARIANTS))
    ap.add_argument("--temps", default="0.7:0.8,1.0:1.0,1.15:1.0", help="逗号分隔的 temperature:top_p 列表")
    ap.add_argument("--n", type=int, default=8, help="每题采样数 G（与 GRPO 对齐）")
    ap.add_argument("--max-tokens", type=int, default=256, help="首轮只需看到发不发 <tool_call>，256 足够")
    ap.add_argument("--easy-limit", type=int, default=20)
    ap.add_argument("--hard-per-family", type=int, default=4)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    items = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line.strip()]
    probe_items = select_probe_items(items, easy_limit=args.easy_limit, hard_per_family=args.hard_per_family)
    if not probe_items:
        print("没有抽到任何样本", file=sys.stderr)
        return 1

    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    render = build_render(tokenizer, tools=PYTHON_TOOL, thinking=ENABLE_THINKING)
    system_prompt = TOOL_PROMPT_VARIANTS[args.prompt_variant]

    prompts = [
        render([{"role": "system", "content": system_prompt}, {"role": "user", "content": it["question"]}])
        for it in probe_items
    ]
    families = [str(it.get("family", "unknown")) for it in probe_items]

    caps = torch.cuda.get_device_capability(0)
    dtype = "bfloat16" if caps[0] >= 8 and torch.cuda.is_bf16_supported() else "float16"
    llm = LLM(
        model=args.model,
        dtype=dtype,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        trust_remote_code=True,
    )

    for temp, top_p in parse_temp_grid(args.temps):
        params = SamplingParams(
            n=args.n,
            temperature=temp,
            top_p=top_p,
            max_tokens=args.max_tokens,
            seed=args.seed,
        )
        req_outputs = llm.generate(prompts, params, use_tqdm=False)
        grouped = [[cand.text for cand in req.outputs] for req in req_outputs]
        stats = summarize_call_groups(families, grouped)
        label = f"model={Path(args.model).name} variant={args.prompt_variant} T={temp} top_p={top_p} G={args.n}"
        print(format_report(label, stats), flush=True)
        print(flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
