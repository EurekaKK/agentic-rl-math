"""Prompt 模板。

ReAct 的工具接口在 Day 19 定下来：``<tool_call>`` + JSON，和 Qwen 原生工具调用、
verl 的解析器（Day 29）保持同一个格式。prompt Agent（baseline 1）和后面的 RL 训练
用同一个接口，四组对比才公平。
"""

from __future__ import annotations

COT_SYSTEM_PROMPT = (
    "You are a careful math problem solver. "
    "Solve the problem step by step, and put the final answer in \\boxed{}."
)

REACT_SYSTEM_PROMPT = """You are a math problem solver with access to a Python interpreter.

When you need to compute something, call the tool. Write exactly one call per turn:
<tool_call>
{"name": "python", "arguments": {"code": "print(123 * 456)"}}
</tool_call>

The code is a JSON string: use \\n for line breaks, and escape quotes inside strings.
Only the Python standard library is available. Print every value you need, because
the tool only returns what the program prints.

The tool replies with:
<observation>
python exit_code=0 duration=0.04s
stdout:
56088
stderr:
(empty)
</observation>

Rules:
- Read the observation before deciding the next step. If the code failed, fix it and call again.
- Do not invent observations; wait for the real one.
- When you know the final answer, do not call the tool again. Write the answer in \\boxed{}.
"""


# 工具 schema 通过 chat template 的 ``tools=`` 参数注入时用这个短版 system prompt：
# 调用格式由模板负责，这里只讲策略（什么时候用、怎么收尾）。Day 20 实测：Qwen3-1.7B
# 用长版正文 prompt 一次都不调用，换成 tools= 后立刻开始调用。
REACT_TOOL_SYSTEM_PROMPT = """You are a math problem solver with access to a Python interpreter tool.

Use the tool for arithmetic, brute force, or checking your work. Only the Python
standard library is available; print every value you need, because the tool only
returns what the program prints.

Each call runs in a fresh process: variables from earlier calls are NOT kept. Put
everything a computation needs into one snippet.

When you know the final answer, stop calling the tool and write it in \\boxed{}.
"""
