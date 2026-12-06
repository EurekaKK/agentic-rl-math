"""工具版数据（Day 30）：给 verl 的多轮 rollout 用。

和 Day 23 的 CoT 版数据相比只有两处差别：

1. **system prompt 换成工具版**（:data:`REACT_TOOL_SYSTEM_PROMPT`）——和 baseline 1
   （prompt Agent）用同一个 prompt，四组对比才可比；
2. **``extra_info`` 里加 ``need_tools_kwargs`` 和 ``tools_kwargs``**——verl 用它在
   每次工具调用前把预算传给工具（``tool_agent_loop.py:486`` 的 ``create_kwargs``）。

题目、gold、``index`` 的生成逻辑完全复用 :func:`agentic_rl.data.math_datasets.build_records`。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agentic_rl.config import MAX_TOOL_OUTPUT_CHARS, SANDBOX_MEMORY_MB, SANDBOX_TIMEOUT_S
from agentic_rl.data.math_datasets import (
    DATA_SOURCES,
    build_records,
    load_gsm8k,
    load_math,
    write_parquet,
)
from agentic_rl.prompts import REACT_TOOL_SYSTEM_PROMPT, TOOL_PROMPT_VARIANTS


def resolve_tool_system_prompt(prompt_variant: str = "default") -> str:
    """按变体名取工具版 system prompt（与评测侧共用单一来源）。"""
    if prompt_variant not in TOOL_PROMPT_VARIANTS:
        raise ValueError(
            f"未知 prompt_variant={prompt_variant!r}，可选：{sorted(TOOL_PROMPT_VARIANTS)}"
        )
    return TOOL_PROMPT_VARIANTS[prompt_variant]


def tool_parquet_name(dataset: str, split: str = "train", prompt_variant: str = "default") -> str:
    """default 保持旧文件名 ``{dataset}_{split}_tool.parquet``，其余变体附后缀。"""
    if prompt_variant == "default":
        return f"{dataset}_{split}_tool.parquet"
    return f"{dataset}_{split}_tool_{prompt_variant}.parquet"


def default_tools_kwargs() -> dict[str, Any]:
    """每个样本传给 pytest 工具的初始化参数（verl 的 ``create_kwargs``）。"""
    return {
        "python": {
            "create_kwargs": {
                "timeout_s": SANDBOX_TIMEOUT_S,
                "memory_mb": SANDBOX_MEMORY_MB,
                "max_output_chars": MAX_TOOL_OUTPUT_CHARS,
            }
        }
    }


def build_tool_records(
    rows: list[dict[str, str]],
    dataset: str,
    *,
    split: str = "train",
    tools_kwargs: dict[str, Any] | None = None,
    prompt_variant: str = "default",
) -> list[dict[str, Any]]:
    """在 CoT 版样本的基础上换成工具版 prompt 和 ``tools_kwargs``。"""
    # 按题面给 task_family：选择性调用奖励（2026-11-24）需要知道这题该不该调工具。
    # 规则：mod/幂 → mod_pow；递推 → iterate；长串加 → long_sum；除 → big_div；乘 → big_mul。
    def classify(q: str) -> str:
        low = q.lower()
        if "mod " in low and ("^" in low or "pow" in low):
            return "mod_pow"
        if "iterate" in low or "recurs" in low or "x_{" in low or "x_0" in low:
            return "iterate"
        if " + " in q and q.count("+") >= 5:
            return "long_sum"
        if "÷" in q or "/" in q:
            return "big_div"
        if "×" in q or "*" in q:
            return "big_mul"
        return "unknown"

    system_prompt = resolve_tool_system_prompt(prompt_variant)
    records = build_records(
        rows,
        dataset,
        split=split,
        system_prompt=system_prompt,
        extra_extra_info={
            "need_tools_kwargs": True,
            "tools_kwargs": tools_kwargs or default_tools_kwargs(),
        },
    )
    # build_records 返回的 extra_info 是全局的，这里按题补上 task_family
    for rec in records:
        q = rec["extra_info"].get("question", "")
        rec["extra_info"]["task_family"] = classify(q)
    return records


def to_tool_parquet(
    dataset: str,
    out_dir: Path,
    *,
    split: str = "train",
    limit: int | None = None,
    seed: int = 42,
    tools_kwargs: dict[str, Any] | None = None,
    from_cot: str | Path | None = None,
    prompt_variant: str = "default",
) -> Path:
    """加载 + 转换 + 落盘，默认文件名 ``{dataset}_{split}_tool.parquet``。

    ``from_cot`` 给了且文件存在时，直接拿 Day 23 已经生成好的 CoT 版 parquet 改造，
    不碰网络：云上重跑时数据集下载经常断（``http.client.IncompleteRead``），而
    CoT 包在盘上、内容完全等价。
    """
    resolve_tool_system_prompt(prompt_variant)
    dst = Path(out_dir) / tool_parquet_name(dataset, split, prompt_variant)
    if from_cot is not None and Path(from_cot).exists():
        return rewrite_cot_parquet(
            Path(from_cot),
            dst,
            tools_kwargs=tools_kwargs,
            prompt_variant=prompt_variant,
        )

    if dataset == "gsm8k":
        rows = load_gsm8k(split)
    elif dataset == "math":
        rows = load_math(split, limit=limit, seed=seed)
    else:
        raise ValueError(f"未知数据集 {dataset}，只支持 {sorted(DATA_SOURCES)}")

    records = build_tool_records(
        rows,
        dataset,
        split=split,
        tools_kwargs=tools_kwargs,
        prompt_variant=prompt_variant,
    )
    if limit is not None:
        records = records[:limit]
    return write_parquet(records, dst)


def rewrite_cot_parquet(
    src: str | Path,
    dst: str | Path,
    *,
    tools_kwargs: dict[str, Any] | None = None,
    prompt_variant: str = "default",
) -> Path:
    """把 CoT 版 parquet 改造成工具版：只换 system prompt、补 ``tools_kwargs``。

    ``index`` 不动——它决定 GRPO 的组内分组，训练和评测两侧必须一致。
    """
    import pyarrow.parquet as pq

    system_prompt = resolve_tool_system_prompt(prompt_variant)
    records: list[dict[str, Any]] = []
    for row in pq.read_table(Path(src)).to_pylist():
        prompt = [dict(message) for message in row["prompt"]]
        if not prompt or prompt[0].get("role") != "system":
            raise ValueError(f"{src}: 第一条消息不是 system，格式不对")
        prompt[0] = {"role": "system", "content": system_prompt}
        extra_info = dict(row["extra_info"])
        extra_info["need_tools_kwargs"] = True
        extra_info["tools_kwargs"] = tools_kwargs or default_tools_kwargs()
        records.append({**row, "prompt": prompt, "extra_info": extra_info})
    return write_parquet(records, Path(dst))
