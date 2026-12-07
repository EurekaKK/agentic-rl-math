#!/usr/bin/env python3
"""双教师在策略蒸馏（MOPD, Multi-Teacher On-Policy Distillation）训练脚本。

借鉴 MiniMax M4 技术报告的「Scale-Out-Then-Scale-In」范式，将两个已训好的互补专家
融合为单一的统一模型（统一使用 ``cot_first`` 接口）：

- 专家 1（``--teacher-math``）：``cotfirst_d005``（``cot_first`` prompt，擅长 GSM8K / MATH / easy 0 调用）
- 专家 2（``--teacher-tool``）：``ecost_d05``（``default`` prompt，擅长 musttool 多步算术难题 97%）
- 学生模型（``--student``）：初始化自 ``cotfirst_d005``，在混合题上做真实多轮沙箱 on-policy rollout，
  按题型路由给对应专家算逐 token 分块精确 KL/JSD（工具 observation 段 ``response_mask=0``）。

云端 48G 正式训练示例::
    python scripts/train_mopd.py \
        --student /root/autodl-tmp/data/models/cotfirst_d005 \
        --teacher-math /root/autodl-tmp/data/models/cotfirst_d005 \
        --teacher-tool /root/autodl-tmp/data/models/ecost_d05 \
        --gsm /root/autodl-tmp/data/processed/gsm8k_train.parquet \
        --math /root/autodl-tmp/data/processed/math_train.parquet \
        --musttool /root/autodl-tmp/data/datasets/musttool.jsonl \
        --out /root/autodl-tmp/checkpoints/mopd_qwen3_1_7b \
        --steps 40 --batch-size 16 --lr 2e-5 --kl-mode jsd --fp32-master
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl.agent.parse import format_observation, parse_tool_call  # noqa: E402
from agentic_rl.agent.render import PYTHON_TOOL, build_render  # noqa: E402
from agentic_rl.config import (  # noqa: E402
    ENABLE_THINKING,
    MAX_TOOL_OUTPUT_CHARS,
    SANDBOX_MEMORY_MB,
    SANDBOX_TIMEOUT_S,
)
from agentic_rl.distill.mopd import (  # noqa: E402
    TOOL_TEACHER_FAMILIES,
    AlignedTrajectory,
    align_student_teacher_ids,
    chunked_distill_loss,
    route_teacher,
)
from agentic_rl.prompts import TOOL_PROMPT_VARIANTS  # noqa: E402
from agentic_rl.rewards.answer import grade  # noqa: E402
from agentic_rl.sandbox.python_exec import run_python  # noqa: E402


@dataclass(frozen=True)
class ProblemItem:
    question: str
    gold: str
    dataset: str
    task_family: str


def load_pools(
    *,
    gsm_path: str | None,
    math_path: str | None,
    musttool_path: str,
    easy_repeat: int = 8,
    max_per_source: int | None = None,
) -> tuple[list[ProblemItem], list[ProblemItem]]:
    """加载并拆分为两个路由池：``math_pool``（路由给 T_math）与 ``tool_pool``（路由给 T_tool）。"""
    math_pool: list[ProblemItem] = []
    tool_pool: list[ProblemItem] = []

    def _load_parquet(path: str, dataset: str) -> list[ProblemItem]:
        rows = pq.read_table(path).to_pylist()
        if max_per_source:
            rows = rows[:max_per_source]
        items: list[ProblemItem] = []
        for row in rows:
            info = row.get("extra_info") or {}
            q = str(info.get("question") or "")
            if not q and row.get("prompt"):
                q = str(row["prompt"][-1].get("content", ""))
            gt = str((row.get("reward_model") or {}).get("ground_truth") or info.get("answer") or "")
            if q and gt:
                items.append(ProblemItem(question=q, gold=gt, dataset=dataset, task_family="unknown"))
        return items

    if gsm_path and Path(gsm_path).exists():
        math_pool.extend(_load_parquet(gsm_path, "gsm8k"))
    if math_path and Path(math_path).exists():
        math_pool.extend(_load_parquet(math_path, "math"))

    must_raw = [json.loads(line) for line in Path(musttool_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    for it in must_raw:
        fam = str(it.get("family", "unknown"))
        gt = str(it["answer"]).split("####")[-1].strip()
        item = ProblemItem(question=str(it["question"]), gold=gt, dataset="gsm8k", task_family=fam)
        if route_teacher("gsm8k", fam) == "tool":
            tool_pool.append(item)
        else:
            # 适当重复 easy / big_mul，确保 math_pool 里持续有简单算术锚定低调用
            for _ in range(easy_repeat):
                math_pool.append(item)

    if not math_pool or not tool_pool:
        raise RuntimeError(f"数据池为空：math_pool={len(math_pool)}, tool_pool={len(tool_pool)}")
    return math_pool, tool_pool


def build_tool_observation_suffix(
    tokenizer,
    render_fn,
    *,
    system_prompt: str,
    question: str,
    assistant_text: str,
    observation_text: str,
) -> list[int]:
    """用与评测完全一致的 chat template 计算工具回包 + 下一轮续写前缀的精确 token 序列。

    不手工硬拼 ``<|im_start|>`` / ``<think>``，避免任何模板错配；这段返回的所有 token
    都会被标上 ``response_mask = 0``（不进蒸馏 loss，只留在 attention 上下文）。
    """
    prefix_no_obs = render_fn(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]
    )
    # 对比「截止到 assistant 结束」与「追加 observation + 下一轮 generation prompt」的差值
    # 注意：用 role="user" 包 observation，与 src/agentic_rl/agent/react.py 评测口径逐字一致
    with_assistant = prefix_no_obs + assistant_text
    eos = tokenizer.eos_token or ""
    if eos and not with_assistant.endswith(eos):
        with_assistant_closed = with_assistant + eos + "\n"
    else:
        with_assistant_closed = with_assistant

    full_next = render_fn(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
            {"role": "assistant", "content": assistant_text},
            {"role": "user", "content": observation_text},
        ]
    )
    # 找到 full_next 里 observation 起始点：优先按 observation_text 定位，稳健回退
    idx = full_next.rfind(observation_text)
    if idx != -1:
        # 向前找最近的 role 头部（如 <|im_start|>user），确保完整包含消息边界 token
        header_start = full_next.rfind("<|im_start|>", 0, idx)
        if header_start != -1:
            # 包含 assistant 结束符（若模型自己没生成 eos）+ user observation + 下一轮 assistant 前缀
            suffix_str = full_next[header_start:]
            if eos and not assistant_text.endswith(eos):
                suffix_str = eos + "\n" + suffix_str
            return tokenizer.encode(suffix_str, add_special_tokens=False)

    # 回退（兼容非 Qwen 模板的单元测试 / 0.5B 模型）
    delta = full_next[len(with_assistant_closed) :] if full_next.startswith(with_assistant_closed) else f"\n{observation_text}\n"
    return tokenizer.encode(delta, add_special_tokens=False)


def _generate_batch_ids(
    model,
    tokenizer,
    prompts_ids: list[list[int]],
    *,
    device: torch.device,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> list[list[int]]:
    """左 padding 批量生成，返回每条样本新生成的 token IDs（去掉尾部 pad）。"""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    max_len = max(len(p) for p in prompts_ids)
    input_ids = []
    attn_mask = []
    for p in prompts_ids:
        pad = max_len - len(p)
        input_ids.append([pad_id] * pad + p)
        attn_mask.append([0] * pad + [1] * len(p))

    inp = torch.tensor(input_ids, dtype=torch.long, device=device)
    msk = torch.tensor(attn_mask, dtype=torch.long, device=device)
    do_sample = temperature > 0.0
    gen_kwargs = {
        "input_ids": inp,
        "attention_mask": msk,
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": pad_id,
        "eos_token_id": tokenizer.eos_token_id,
        "use_cache": True,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    with torch.no_grad():
        out = model.generate(**gen_kwargs)

    results: list[list[int]] = []
    eos_id = tokenizer.eos_token_id
    for i in range(len(prompts_ids)):
        new_ids = out[i, max_len:].tolist()
        # 截到第一个 eos（保留 eos 本身让模型学会正确收尾）
        if eos_id is not None and eos_id in new_ids:
            end_pos = new_ids.index(eos_id) + 1
            new_ids = new_ids[:end_pos]
        else:
            while new_ids and new_ids[-1] == pad_id:
                new_ids.pop()
        results.append(new_ids)
    return results


def rollout_on_policy_batch(
    student_model,
    tokenizer,
    items: list[ProblemItem],
    *,
    device: torch.device,
    student_variant: str = "cot_first",
    teacher_tool_variant: str = "default",
    teacher_math_variant: str = "cot_first",
    max_turns: int = 4,
    max_new_tokens: int = 512,
    max_seq_len: int = 3072,
    temperature: float = 0.8,
    top_p: float = 0.95,
) -> list[AlignedTrajectory]:
    """用当前学生模型批量跑多轮真实 Python 沙箱 rollout，并对齐到对应领域教师的 prompt。"""
    was_training = student_model.training
    gc_enabled = getattr(student_model, "is_gradient_checkpointing", False)
    if gc_enabled:
        student_model.gradient_checkpointing_disable()
    student_model.eval()

    render = build_render(tokenizer, tools=PYTHON_TOOL, thinking=ENABLE_THINKING)
    s_sys = TOOL_PROMPT_VARIANTS[student_variant]

    # 初始化每条样本的 prompt 与状态
    student_prompts: list[list[int]] = []
    teacher_prompts: list[list[int]] = []
    roles: list[Literal["tool", "math"]] = []
    for it in items:
        role = route_teacher(it.dataset, it.task_family)
        roles.append(role)
        t_sys = TOOL_PROMPT_VARIANTS[teacher_tool_variant if role == "tool" else teacher_math_variant]
        s_str = render([{"role": "system", "content": s_sys}, {"role": "user", "content": it.question}])
        t_str = render([{"role": "system", "content": t_sys}, {"role": "user", "content": it.question}])
        student_prompts.append(tokenizer.encode(s_str, add_special_tokens=False))
        teacher_prompts.append(tokenizer.encode(t_str, add_special_tokens=False))

    resp_ids_list: list[list[int]] = [[] for _ in items]
    resp_mask_list: list[list[int]] = [[] for _ in items]
    last_texts: list[str] = ["" for _ in items]
    call_counts: list[int] = [0 for _ in items]
    active = list(range(len(items)))

    with ThreadPoolExecutor(max_workers=8) as pool:
        for turn in range(max_turns):
            if not active:
                break
            cur_prompts = [student_prompts[i] + resp_ids_list[i] for i in active]
            # 防止超长上下文打爆生成
            valid_active = [idx for idx, p in zip(active, cur_prompts) if len(p) + 32 < max_seq_len]
            if not valid_active:
                break
            valid_prompts = [student_prompts[i] + resp_ids_list[i] for i in valid_active]
            step_budget = min(max_new_tokens, max(64, max_seq_len - max(len(p) for p in valid_prompts)))

            gen_batch = _generate_batch_ids(
                student_model,
                tokenizer,
                valid_prompts,
                device=device,
                max_new_tokens=step_budget,
                temperature=temperature,
                top_p=top_p,
            )

            next_active: list[int] = []
            pending_exec: list[tuple[int, str, str]] = []
            for idx, new_ids in zip(valid_active, gen_batch):
                if not new_ids:
                    continue
                resp_ids_list[idx].extend(new_ids)
                resp_mask_list[idx].extend([1] * len(new_ids))  # assistant 生成段：mask = 1
                gen_text = tokenizer.decode(new_ids, skip_special_tokens=False)
                last_texts[idx] = gen_text
                call = parse_tool_call(gen_text)
                if call is not None and turn + 1 < max_turns:
                    call_counts[idx] += 1
                    pending_exec.append((idx, gen_text, call.code))

            if pending_exec:
                futs = [
                    (
                        idx,
                        gen_text,
                        pool.submit(
                            run_python,
                            code,
                            timeout_s=SANDBOX_TIMEOUT_S,
                            memory_mb=SANDBOX_MEMORY_MB,
                            max_output_chars=MAX_TOOL_OUTPUT_CHARS,
                        ),
                    )
                    for idx, gen_text, code in pending_exec
                ]
                for idx, gen_text, fut in futs:
                    obs = format_observation(fut.result())
                    obs_ids = build_tool_observation_suffix(
                        tokenizer,
                        render,
                        system_prompt=s_sys,
                        question=items[idx].question,
                        assistant_text=gen_text,
                        observation_text=obs,
                    )
                    resp_ids_list[idx].extend(obs_ids)
                    resp_mask_list[idx].extend([0] * len(obs_ids))  # 工具观察段与边界：mask = 0
                    next_active.append(idx)

            active = next_active

    if gc_enabled:
        student_model.gradient_checkpointing_enable()
    if was_training:
        student_model.train()

    trajs: list[AlignedTrajectory] = []
    for i, it in enumerate(items):
        ok = grade(last_texts[i], it.gold, it.dataset).correct if last_texts[i] else False
        trajs.append(
            align_student_teacher_ids(
                student_prompts[i],
                teacher_prompts[i],
                resp_ids_list[i],
                resp_mask_list[i],
                teacher_role=roles[i],
                max_seq_len=max_seq_len,
                num_tool_calls=call_counts[i],
                correct=ok,
            )
        )
    return trajs


def run_behavior_probe(
    student_model,
    tokenizer,
    musttool_path: str,
    *,
    device: torch.device,
    student_variant: str = "cot_first",
    n_easy: int = 5,
    n_hard_per_fam: int = 2,
) -> tuple[int, int, int, int]:
    """实时行为探针：分别测 easy 与 4 个难题家族在贪心生成前 96 token 时发出 <tool_call> 的数量。"""
    was_training = student_model.training
    gc_enabled = getattr(student_model, "is_gradient_checkpointing", False)
    if gc_enabled:
        student_model.gradient_checkpointing_disable()
    student_model.eval()

    render = build_render(tokenizer, tools=PYTHON_TOOL, thinking=ENABLE_THINKING)
    s_sys = TOOL_PROMPT_VARIANTS[student_variant]
    rows = [json.loads(l) for l in Path(musttool_path).read_text(encoding="utf-8").splitlines() if l.strip()]

    easy_qs = [r["question"] for r in rows if r.get("family") == "easy"][:n_easy]
    hard_qs: list[str] = []
    for fam in sorted(TOOL_TEACHER_FAMILIES):
        hard_qs.extend([r["question"] for r in rows if r.get("family") == fam][:n_hard_per_fam])

    all_qs = easy_qs + hard_qs
    prompts = [
        tokenizer.encode(render([{"role": "system", "content": s_sys}, {"role": "user", "content": q}]), add_special_tokens=False)
        for q in all_qs
    ]
    gen = _generate_batch_ids(
        student_model, tokenizer, prompts, device=device, max_new_tokens=96, temperature=0.0, top_p=1.0
    )
    texts = [tokenizer.decode(ids, skip_special_tokens=False) for ids in gen]
    easy_hits = sum(1 for t in texts[: len(easy_qs)] if parse_tool_call(t) is not None)
    hard_hits = sum(1 for t in texts[len(easy_qs) :] if parse_tool_call(t) is not None)

    if gc_enabled:
        student_model.gradient_checkpointing_enable()
    if was_training:
        student_model.train()
    return easy_hits, len(easy_qs), hard_hits, len(hard_qs)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--student", required=True, help="学生模型初始权重目录")
    ap.add_argument("--teacher-math", required=True, help="推理领域教师权重（如 cotfirst_d005）")
    ap.add_argument("--teacher-tool", required=True, help="算术工具领域教师权重（如 ecost_d05）")
    ap.add_argument("--gsm", default=None, help="gsm8k_train.parquet 路径")
    ap.add_argument("--math", default=None, help="math_train.parquet 路径")
    ap.add_argument("--musttool", required=True, help="musttool.jsonl 路径")
    ap.add_argument("--out", required=True, help="输出合并后的 HF 权重目录")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=16, help="每步总题目数（50% math_pool + 50% tool_pool）")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup-steps", type=int, default=4)
    ap.add_argument("--kl-mode", default="jsd", choices=["forward", "reverse", "jsd"])
    ap.add_argument("--kl-temp", type=float, default=1.0)
    ap.add_argument("--chunk-size", type=int, default=512)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--max-seq-len", type=int, default=3072)
    ap.add_argument("--rollout-temp", type=float, default=0.8)
    ap.add_argument("--rollout-top-p", type=float, default=0.95)
    ap.add_argument("--student-variant", default="cot_first", choices=sorted(TOOL_PROMPT_VARIANTS))
    ap.add_argument("--teacher-math-variant", default="cot_first", choices=sorted(TOOL_PROMPT_VARIANTS))
    ap.add_argument("--teacher-tool-variant", default="default", choices=sorted(TOOL_PROMPT_VARIANTS))
    ap.add_argument("--probe-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--fp32-master", action="store_true", help="学生以 fp32 主权重 + bf16 autocast 训练（48G 卡推荐）")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-per-source", type=int, default=None, help="冒烟时限制每个 parquet 读取行数")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    else:
        device = torch.device(args.device)

    tokenizer = AutoTokenizer.from_pretrained(args.student, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    math_pool, tool_pool = load_pools(
        gsm_path=args.gsm,
        math_path=args.math,
        musttool_path=args.musttool,
        max_per_source=args.max_per_source,
    )
    print(f"[mopd] device={device} math_pool={len(math_pool)} tool_pool={len(tool_pool)}", flush=True)

    is_cuda = device.type == "cuda"
    student_dtype = torch.float32 if (args.fp32_master or not is_cuda) else torch.bfloat16
    teacher_dtype = torch.bfloat16 if is_cuda else torch.float32
    autocast_dtype = torch.bfloat16 if (is_cuda and args.fp32_master) else None

    student = AutoModelForCausalLM.from_pretrained(
        args.student, torch_dtype=student_dtype, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    if is_cuda:
        student.gradient_checkpointing_enable()
    student.train()

    # 若两位教师指向同一目录（例如本地冒烟），复用对象节省内存
    t_math = AutoModelForCausalLM.from_pretrained(
        args.teacher_math, torch_dtype=teacher_dtype, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    t_math.eval().requires_grad_(False)

    if Path(args.teacher_tool).resolve() == Path(args.teacher_math).resolve():
        t_tool = t_math
    else:
        t_tool = AutoModelForCausalLM.from_pretrained(
            args.teacher_tool, torch_dtype=teacher_dtype, attn_implementation="sdpa", trust_remote_code=True
        ).to(device)
        t_tool.eval().requires_grad_(False)

    teachers = {"math": t_math, "tool": t_tool}
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)

    def lr_at(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * (step + 1) / max(args.warmup_steps, 1)
        prog = (step - args.warmup_steps) / max(args.steps - args.warmup_steps, 1)
        return args.lr * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    if args.probe_every > 0:
        eh, en, hh, hn = run_behavior_probe(
            student, tokenizer, args.musttool, device=device, student_variant=args.student_variant
        )
        print(f"  [probe step 0] easy_calls={eh}/{en}  hard_calls={hh}/{hn}", flush=True)

    half_bs = max(args.batch_size // 2, 1)
    for step in range(1, args.steps + 1):
        t0 = time.time()
        batch_items = random.choices(math_pool, k=half_bs) + random.choices(tool_pool, k=args.batch_size - half_bs)
        random.shuffle(batch_items)

        trajs = rollout_on_policy_batch(
            student,
            tokenizer,
            batch_items,
            device=device,
            student_variant=args.student_variant,
            teacher_tool_variant=args.teacher_tool_variant,
            teacher_math_variant=args.teacher_math_variant,
            max_turns=args.max_turns,
            max_new_tokens=args.max_new_tokens,
            max_seq_len=args.max_seq_len,
            temperature=args.rollout_temp,
            top_p=args.rollout_top_p,
        )

        optimizer.zero_grad(set_to_none=True)
        valid_trajs = [tr for tr in trajs if any(tr.response_mask)]
        if not valid_trajs:
            print(f"step {step}/{args.steps}: 空有效轨迹，跳过", flush=True)
            continue

        loss_by_role = {"math": [], "tool": []}
        calls_by_role = {"math": [], "tool": []}
        acc_by_role = {"math": [], "tool": []}

        scale = 1.0 / len(valid_trajs)
        for tr in valid_trajs:
            loss, n_sup = chunked_distill_loss(
                student,
                teachers[tr.teacher_role],
                tr,
                device=device,
                mode=args.kl_mode,
                temperature=args.kl_temp,
                chunk_size=args.chunk_size,
                autocast_dtype=autocast_dtype,
            )
            if n_sup > 0:
                (loss * scale).backward()
                loss_by_role[tr.teacher_role].append(float(loss.item()))
                calls_by_role[tr.teacher_role].append(tr.num_tool_calls)
                acc_by_role[tr.teacher_role].append(1.0 if tr.correct else 0.0)

        cur_lr = lr_at(step - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        grad_norm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        def _avg(xs: list[float]) -> float:
            return sum(xs) / len(xs) if xs else 0.0

        dt = time.time() - t0
        print(
            f"step {step:2d}/{args.steps} ({dt:5.1f}s) lr={cur_lr:.2e} gnorm={grad_norm:.2f} | "
            f"math: loss={_avg(loss_by_role['math']):.4f} calls={_avg(calls_by_role['math']):.2f} acc={_avg(acc_by_role['math']):.0%} | "
            f"tool: loss={_avg(loss_by_role['tool']):.4f} calls={_avg(calls_by_role['tool']):.2f} acc={_avg(acc_by_role['tool']):.0%}",
            flush=True,
        )

        if args.probe_every > 0 and step % args.probe_every == 0:
            eh, en, hh, hn = run_behavior_probe(
                student, tokenizer, args.musttool, device=device, student_variant=args.student_variant
            )
            print(f"  [probe step {step}] easy_calls={eh}/{en}  hard_calls={hh}/{hn}", flush=True)

        if args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
            ckpt_dir = Path(args.out) / f"step_{step}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            student.save_pretrained(ckpt_dir, safe_serialization=True)
            tokenizer.save_pretrained(ckpt_dir)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if is_cuda and args.fp32_master:
        student.to(torch.bfloat16)
    student.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)
    print(f"[mopd] 训练完成，模型已保存至 {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
