"""把一次 rollout 的 ``response_mask`` 切成「模型生成 / 工具观察」段落（Day 31）。

冒烟时要回答的问题只有一个：**工具返回的 token 有没有被排除在 loss 之外**。
verl 的约定是 ``AgentLoopOutput.response_mask`` —— 1 表示模型自己生成的 token
（要算 loss），0 表示工具返回 / 模板补的 token（不算 loss）。这个模块不依赖 verl，
只做三件事：

- ``split_mask_segments``：按 mask 连续段切 token，并解出每段文本；
- ``check_mask``：几条能用断言写出来的性质，判「mask 坏了」；
- ``format_mask_report``：打印成人能看的表格。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MaskSegment:
    mask: int
    token_count: int
    text: str


def _one_line(text: str, max_chars: int) -> str:
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f" …(+{len(text) - max_chars} chars)"


def split_mask_segments(
    token_ids: list[int],
    response_mask: list[int],
    decode,
    *,
    max_chars: int = 200,
) -> list[MaskSegment]:
    """按 mask 的连续段切分，返回每段的 mask 值、token 数和解码文本。

    ``decode`` 接收 token id 列表、返回字符串（一般是 ``tokenizer.decode``）。
    """
    if len(token_ids) != len(response_mask):
        raise ValueError(f"token_ids 和 response_mask 长度不一致: {len(token_ids)} vs {len(response_mask)}")

    segments: list[MaskSegment] = []
    start = 0
    for index in range(1, len(response_mask) + 1):
        if index == len(response_mask) or response_mask[index] != response_mask[start]:
            ids = token_ids[start:index]
            segments.append(
                MaskSegment(
                    mask=response_mask[start],
                    token_count=len(ids),
                    text=_one_line(decode(ids), max_chars),
                )
            )
            start = index
    return segments


def check_mask(response_mask: list[int], *, tools_called: bool = False) -> list[str]:
    """返回发现的问题；空列表表示 mask 形态符合多轮工具 rollout 的预期。"""
    problems: list[str] = []
    if not response_mask:
        return ["response_mask 是空的"]
    if set(response_mask) - {0, 1}:
        problems.append(f"mask 里出现了 0/1 以外的值: {sorted(set(response_mask))}")
    if response_mask[0] != 1:
        problems.append("第一段不是模型生成的 token（mask[0] != 1）")
    zero_count = response_mask.count(0)
    if tools_called and zero_count == 0:
        problems.append("工具被调用了，但 mask 全为 1：工具返回的 token 会进 loss")
    if not tools_called and zero_count > 0:
        problems.append(f"没有工具调用，却有 {zero_count} 个 mask=0 的 token")
    return problems


def format_mask_report(
    token_ids: list[int],
    response_mask: list[int],
    decode,
    *,
    index: int = 0,
    tools_called: bool = False,
    tool_time: float = 0.0,
    num_turns: int = 0,
    max_chars: int = 200,
) -> str:
    """生成一段可直接 print 到训练日志里的报告。"""
    segments = split_mask_segments(token_ids, response_mask, decode, max_chars=max_chars)
    problems = check_mask(response_mask, tools_called=tools_called)
    ones = response_mask.count(1)
    zeros = len(response_mask) - ones

    lines = [
        f"[mask-debug] sample {index}: turns={num_turns} tools={'yes' if tools_called else 'no'} "
        f"tool_time={tool_time:.2f}s "
        f"response={len(response_mask)} tok (mask=1: {ones}, mask=0: {zeros}, segments={len(segments)})",
    ]
    for segment in segments:
        lines.append(f"  mask={segment.mask} n={segment.token_count:<4d} | {segment.text}")
    for problem in problems:
        lines.append(f"  !!! {problem}")
    if not problems:
        lines.append("  ok: 工具观察段 mask=0")
    return "\n".join(lines)
