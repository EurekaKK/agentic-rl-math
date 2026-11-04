"""拒绝采样 -> SFT 数据（Day 26 实现）。

流程：

1. 用当前基座模型对训练题采样 ``k`` 条回答（vLLM，temperature > 0）；
2. 用 Day 16 的判分器筛出答对的轨迹；
3. 可选：按长度、格式、工具调用次数过滤；
4. 整理成 SFT 的对话格式，只对 assistant 的 token 算 loss。

这一步是 **baseline 3：SFT** 的数据来源，和纯推理 GRPO、带工具 GRPO 用同一批题。
"""

from __future__ import annotations

from pathlib import Path


def rejection_sample(
    questions: list[str],
    *,
    model: str,
    k: int = 4,
    temperature: float = 0.8,
    max_tokens: int = 1024,
) -> list[dict]:
    """对每道题采样 ``k`` 条，保留答对的轨迹。Day 26 实现。"""
    raise NotImplementedError("Day 26：实现 rejection_sample")


def to_sft_jsonl(samples: list[dict], out_path: Path) -> Path:
    """把筛选后的轨迹写成 SFT 训练用的 jsonl。Day 26 实现。"""
    raise NotImplementedError("Day 26：实现 to_sft_jsonl")
