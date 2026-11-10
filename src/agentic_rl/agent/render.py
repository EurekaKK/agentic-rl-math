"""把 messages 渲染成 prompt（Day 19/20）。

Qwen3 的工具调用**必须**走 chat template 的 ``tools=`` 参数。Day 20 在 A100 上实测：

- 把 ``<tool_call>`` 的格式写在 system prompt 正文里（哪怕给 one-shot 示范），
  Qwen3-1.7B 在 20 道 GSM8K 上一次都没调用过；
- 改用 ``apply_chat_template(messages, tools=[python 的 schema])`` 后，同一个模型
  立刻输出 ``<tool_call>{"name": "python", ...}</tool_call>``。

所以 baseline 1 和后面的训练（verl 的 tool config，Day 29）都用同一份 schema。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

# OpenAI function-calling 风格的 schema；Qwen3 的模板认这个格式，verl 也认。
# 工具声明只有一份，定义在 ``tools/python_tool.py``：训练侧（verl 读 YAML）和
# 评测侧（baseline 1 的 chat template 注入）必须看到**完全相同**的 schema，
# 否则两个方法拿到的工具说明不同，四组对比就不可比（Day 30 发现）。
from agentic_rl.tools.python_tool import PYTHON_TOOL_SCHEMA as PYTHON_TOOL  # noqa: E402

RenderFn = Callable[[Sequence[Mapping[str, str]]], str]


def build_render(
    tokenizer,
    *,
    tools: dict[str, Any] | Sequence[dict[str, Any]] | None = PYTHON_TOOL,
    thinking: bool = False,
) -> RenderFn:
    """返回 ``messages -> prompt`` 的渲染函数。

    模板兼容性按三级退化：``enable_thinking + tools`` → ``tools`` → 什么都不传。
    Qwen3 认 ``enable_thinking``，Qwen2.5 不认；个别模板不认 ``tools``。退化链保证
    换模型时不至于直接崩掉，但**退化后的调用率会掉**，所以评测日志里要记录模型版本。
    """
    tool_list = None
    if isinstance(tools, Mapping):
        tool_list = [dict(tools)]
    elif tools is not None:
        tool_list = [dict(tool) for tool in tools]

    def render(messages) -> str:
        base: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if tool_list:
            base["tools"] = tool_list

        try:
            return tokenizer.apply_chat_template(
                messages, enable_thinking=thinking, **base
            )
        except TypeError:
            pass
        try:
            return tokenizer.apply_chat_template(messages, **base)
        except TypeError:
            base.pop("tools", None)
            return tokenizer.apply_chat_template(messages, **base)

    return render
