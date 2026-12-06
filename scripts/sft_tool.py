#!/usr/bin/env python3
"""最小可用的 SFT：只对 assistant 的 token 算 loss，直接吐 HF 权重。

**为什么不直接用 verl 的 sft_trainer**：verl 0.9.1 的 `sft_trainer` 会 import
`transformers.models.qwen2_vl.modeling_qwen2_vl.Qwen2VLCausalLMOutputWithPast`，
而这个符号在装着的 transformers 版本里已经没了 → `ImportError`，连 import 都过不去
（2026-11-20 实测）。为了一个 1.7B 的格式微调去动 transformers 版本、再冒着把 RL 那条
已跑通的链路弄坏的风险，不值得。这里用 100 行做完同一件事。

**mask 怎么切**（关键）：Qwen3 的 chat template 不支持 `return_assistant_tokens_mask`
（没有 `{% generation %}`），所以用「渲染前缀 + 字符边界 → offset mapping」：
对每条样本算出 `render(messages[:k])` 的字符长度 c_k，再借 fast tokenizer 的
offset mapping 把 `[c_{k-1}, c_k)` 映射成 token 区间，只有 assistant 轮次的区间进 loss。
这样工具调用块、`<tool_response>` 都不会被学，和 RL 时的 `response_mask` 口径一致。
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agentic_rl.tools.python_tool import PYTHON_TOOL_SCHEMA  # noqa: E402

IGNORE = -100


def render(tokenizer, messages, *, tools=None, enable_thinking=False) -> str:
    """按 **评测/RL 用的同一套参数** 渲染。

    ``enable_thinking`` 必须显式传给模板，否则默认是 True，而评测（`eval_react.py`
    和 verl 的 `apply_chat_template_kwargs.enable_thinking=false`）用的是 False：

    - False → assistant 轮开头预填 `<|im_start|>assistant\n<think>\n\n</think>\n\n`
    - True  → 只到 `<|im_start|>assistant\n`，内容紧接着写

    2026-11-30 全参 SFT 就栽在这里：训练时调用轮渲染成 `assistant\n<tool_call>`，
    评测时模型被迫从「已闭合的 think 块之后」续写——这个位置训练里只在**给出最终答案**时见过，
    于是它学会了「一律直接作答」，三格评测的工具调用率全是 0.00。
    """
    kwargs = {"tokenize": False, "add_generation_prompt": False, "enable_thinking": enable_thinking}
    if tools:
        kwargs["tools"] = [tools]
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        # 老模板不认这两个参数
        kwargs.pop("tools", None)
        kwargs.pop("enable_thinking", None)
        return tokenizer.apply_chat_template(messages, **kwargs)


def assistant_spans(tokenizer, messages, offsets, *, tools=None, enable_thinking=False) -> list[tuple[int, int]]:
    """返回 assistant 轮次对应的 token 区间（左闭右开）。"""
    spans: list[tuple[int, int]] = []
    prev_chars = 0
    for k in range(1, len(messages) + 1):
        chars = len(render(tokenizer, messages[:k], tools=tools, enable_thinking=enable_thinking))
        if messages[k - 1].get("role") == "assistant":
            # offset mapping 里，(start, end) 是字符区间
            idx = [i for i, (s, e) in enumerate(offsets) if s >= prev_chars and e <= chars]
            if idx:
                spans.append((idx[0], idx[-1] + 1))
        prev_chars = chars
    return spans


class ToolSFTDataset(Dataset):
    def __init__(self, rows, tokenizer, *, max_len: int, tools=None, enable_thinking=False):
        self.items: list[dict] = []
        self.skipped = 0
        for row in rows:
            messages = row["messages"]
            text = render(tokenizer, messages, tools=tools, enable_thinking=enable_thinking)
            enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
            ids, offsets = enc["input_ids"], enc["offset_mapping"]
            if len(ids) > max_len:
                self.skipped += 1
                continue
            labels = [IGNORE] * len(ids)
            for start, end in assistant_spans(
                tokenizer, messages, offsets, tools=tools, enable_thinking=enable_thinking
            ):
                for i in range(start, end):
                    labels[i] = ids[i]
            if all(lab == IGNORE for lab in labels):
                self.skipped += 1
                continue
            self.items.append({"input_ids": ids, "labels": labels})

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict:
        return self.items[index]


def collate(batch, pad_id: int):
    longest = max(len(item["input_ids"]) for item in batch)
    input_ids, labels, attn = [], [], []
    for item in batch:
        pad = longest - len(item["input_ids"])
        input_ids.append(item["input_ids"] + [pad_id] * pad)
        labels.append(item["labels"] + [IGNORE] * pad)
        attn.append([1] * len(item["input_ids"]) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(attn),
    }


def masked_lm_loss(model, input_ids, attention_mask, labels, *, chunk: int = 2048):
    """只对 supervised 位置算 CE，logits 分块算。

    `model(**batch)` 会把整批的 logits 都吐出来（batch 8 × 4096 × 151936，bf16 就 10 GB，
    再 upcast 到 fp32 又是 20 GB），L4 的 22 GB 必定 OOM（2026-11-30 实测：第一屏 backward 就炸）。
    这里先只跑 backbone 拿 hidden（同样长度只要 130 MB），再用 labels != -100 把 supervised
    位置 gather 出来，只对这些位置过 lm_head，并按 chunk 分块算 CE —— 数学上和
    `CrossEntropyLoss(ignore_index=-100)` 完全等价（同样是 non-ignored 位置的 mean）。
    """
    backbone = getattr(model, "model", model)
    head = getattr(model, "lm_head", None) or model.get_output_embeddings()
    hidden = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    keep = labels[:, 1:].reshape(-1) != IGNORE
    sel = hidden[:, :-1, :].reshape(-1, hidden.size(-1))[keep]
    tgt = labels[:, 1:].reshape(-1)[keep]
    if tgt.numel() == 0:  # 整批都没有监督位置（理论上不会发生）
        return hidden.sum() * 0.0
    loss = None
    for start in range(0, tgt.numel(), chunk):
        logits = head(sel[start : start + chunk])
        part = F.cross_entropy(logits.float(), tgt[start : start + chunk], reduction="sum")
        loss = part if loss is None else loss + part
    return loss / tgt.numel()


def emit_probe(model, tokenizer, problems, *, tools, n=3, max_new_tokens=16) -> int:
    """让当前模型对 n 道必须工具集的题生成一小段，数有多少条出现 <tool_call>。

    只生成 16 个 token，秒级；用来在训练过程中直接看行为，而不是猜 loss。
    """
    messages_tpl = [
        {"role": "system", "content": "You are a math problem solver with access to a Python interpreter tool.\n\nUse the tool for arithmetic that is long or easy to get wrong. Each call runs in a fresh process. When you know the final answer, write it in \\boxed{}."},
    ]
    hits = 0
    was_training = model.training
    model.eval()
    for problem in problems[:n]:
        messages = messages_tpl + [{"role": "user", "content": problem["question"]}]
        prompt = tokenizer.apply_chat_template(
            messages, tools=[tools] if tools else None, tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        enc = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        text = tokenizer.decode(out[0][enc["input_ids"].shape[-1]:], skip_special_tokens=True)
        hits += "<tool_call>" in text
    if was_training:
        model.train()
    return hits


def load_rows(path: str) -> list[dict]:
    table = pq.read_table(path)
    rows = table.to_pylist()
    out = []
    for row in rows:
        messages = row["messages"]
        if isinstance(messages, str):  # 有些列存的是 JSON 字符串
            messages = json.loads(messages)
        out.append({"messages": messages})
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--max-steps", type=int, default=0, help=">0 时提前截断最大优化步数（用于快速探针验证）")
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=4096)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument(
        "--probe-every", type=int, default=0,
        help="每 N 步做一次生成探针，看模型会不会发 <tool_call>（0=关闭）。2026-11-30 的教训："
             "loss 低≠会调工具，必须直接看生成",
    )
    parser.add_argument("--probe-n", type=int, default=3)
    parser.add_argument("--probe-data", default="/content/agentic_rl/data/datasets/musttool.jsonl")
    parser.add_argument("--no-tools-schema", action="store_true", help="渲染时不注入工具 schema")
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="渲染时开 thinking。默认关（和 eval_react.py / verl 的 enable_thinking=false 一致）",
    )
    parser.add_argument(
        "--fp32-master",
        action="store_true",
        help="模型以 fp32 加载并用 bf16 autocast 前向，避免纯 bf16 参数在 AdamW 小步长下被 ULP 舍入归零"
             "（48G 卡上 1.7B 约占 26G，可安全开启；默认保持纯 bf16 兼容 24G L4）",
    )
    args = parser.parse_args()

    random.seed(0)
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    tools = None if args.no_tools_schema else PYTHON_TOOL_SCHEMA
    rows = load_rows(args.data)
    dataset = ToolSFTDataset(
        rows, tokenizer, max_len=args.max_len, tools=tools, enable_thinking=args.enable_thinking
    )
    print(f"样本 {len(dataset)} 条，超长/无监督被跳过 {dataset.skipped} 条", flush=True)
    if not len(dataset):
        print("没有可用样本", file=sys.stderr)
        return 1

    model_dtype = torch.float32 if args.fp32_master else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=model_dtype,
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    print(f"加载模型 dtype={model_dtype} fp32_master={args.fp32_master}", flush=True)
    model.gradient_checkpointing_enable()
    model.train()

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate(b, tokenizer.pad_token_id),
    )
    steps_per_epoch = math.ceil(len(loader) / args.grad_accum)
    total_steps = max(int(steps_per_epoch * args.epochs), 1)
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    warmup = max(int(total_steps * args.warmup_ratio), 1)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)

    def lr_at(step: int) -> float:
        if step < warmup:
            return args.lr * step / warmup
        progress = (step - warmup) / max(total_steps - warmup, 1)
        return args.lr * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    probe_problems = []
    if args.probe_every:
        probe_path = Path(args.probe_data)
        if probe_path.exists():
            probe_problems = [json.loads(l) for l in probe_path.read_text().splitlines() if l.strip()]

    device = "cuda"
    model.to(device)
    step, micro, running = 0, 0, 0.0
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(math.ceil(args.epochs)):
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=args.fp32_master):
                loss = masked_lm_loss(
                    model, batch["input_ids"], batch["attention_mask"], batch["labels"]
                ) / args.grad_accum
            loss.backward()
            # 打印要还原成「每个 micro-batch 的真实 loss」：loss 已经除过 grad_accum，
            # 之前直接 running/log_every 会让日志少一个 accum 因子（2026-11-30：
            # 日志写 0.26，真实是 2.1，于是误以为收敛了）
            running += float(loss.item()) * args.grad_accum
            micro += 1
            if micro % args.grad_accum == 0:
                for group in optimizer.param_groups:
                    group["lr"] = lr_at(step)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % args.log_every == 0:
                    print(f"step {step}/{total_steps} loss {running / args.log_every:.4f} lr {lr_at(step):.2e}", flush=True)
                    running = 0.0
                if args.probe_every and step % args.probe_every == 0:
                    hits = emit_probe(model, tokenizer, probe_problems, tools=tools, n=args.probe_n)
                    print(f"  [probe] step {step}: {hits}/{args.probe_n} 条发出 <tool_call>", flush=True)
            if step >= total_steps:
                break
        if step >= total_steps:
            break

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.fp32_master:
        # 存盘仍转回 bf16（3.3 GB），与 vLLM / verl 权重口径一致
        model.to(torch.bfloat16)
    model.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)
    print(f"已保存到 {out_dir}（{step} 步）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
