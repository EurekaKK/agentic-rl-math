"""Prompt 模板。

Day 19 会把 ReAct 的 system prompt 和工具调用格式定下来；这里先放设计约束。
"""

from __future__ import annotations

COT_SYSTEM_PROMPT = (
    "You are a careful math problem solver. "
    "Solve the problem step by step, and put the final answer in \\boxed{}."
)

REACT_SYSTEM_PROMPT = """You are a math problem solver with access to a Python interpreter.

You can call the tool by writing a block like:
<tool_call>
{"name": "python", "arguments": {"code": "..."}}
</tool_call>

The tool returns its stdout/stderr. Use it for arithmetic, brute force, or checking your work.
When you have the final answer, write it in \\boxed{} and do not call the tool again.

Rules:
- Only use the Python standard library.
- Print the values you need; the tool only returns stdout/stderr.
- Do not fabricate tool output.
"""
