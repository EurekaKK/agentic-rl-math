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


# ---------------------------------------------------------------------------
# S1.5 prompt 消融（2026-11-20）：S1 已证明「同一份权重、拿掉工具后 GSM8K +11.0、
# MATH +13.8」，差距在**格式**而不在能力。这里用三个只改 system prompt 的变体，
# 定位到底是格式的哪一部分压掉了建模：
#   - default   ：主实验用的那段（工具优先，没有要求先写计划）
#   - plan_first：要求先写清"已知/所求/算式顺序"，再决定调不调工具
#   - selective ：在上面的基础上再加一句"一两步小算术不值得调工具"
# ---------------------------------------------------------------------------
_PLAN_FIRST_ADDENDUM = """
Before you call the tool for the first time, write the plan in plain text:
- the quantities the problem gives and what is being asked;
- the ordered arithmetic steps you intend to carry out;
- then, and only then, call the tool for one step at a time.

After each observation, re-read your plan and check whether the number you got is the
quantity the plan asked for. If it is not, fix the plan instead of continuing.
"""

_SELECTIVE_ADDENDUM = """
A step that needs only one or two small operations is not worth a tool call: do it in
your head and keep going. Reserve the tool for long arithmetic, brute force, or verifying
a value you are unsure about.
"""

REACT_PLAN_FIRST_SYSTEM_PROMPT = REACT_TOOL_SYSTEM_PROMPT + _PLAN_FIRST_ADDENDUM
REACT_SELECTIVE_SYSTEM_PROMPT = REACT_TOOL_SYSTEM_PROMPT + _PLAN_FIRST_ADDENDUM + _SELECTIVE_ADDENDUM

TOOL_PROMPT_VARIANTS = {
    "default": REACT_TOOL_SYSTEM_PROMPT,
    "plan_first": REACT_PLAN_FIRST_SYSTEM_PROMPT,
    "selective": REACT_SELECTIVE_SYSTEM_PROMPT,
}


# S1.6（2026-11-20）：配对分析证明「光挂 ReAct 提示词、一次工具都不调」就掉
# GSM8K 4.7 点 / MATH 9.5 点。plan_first 与 selective 仍是 ReAct 形态，所以 MATH 没反应。
# 这个变体的思路是把推理**拉回模型本来的长 CoT 形态**：一整段连续解，只在算不动的那一步
# 插一次工具调用，拿到数就接着往下写，要求它不要重新规划。
REACT_COT_FIRST_SYSTEM_PROMPT = """You are a math problem solver with access to a Python interpreter tool.

Solve the problem the way you would on paper: write the whole solution as one continuous piece of
reasoning and math, in the order you would actually do it. Do not split it into a planning phase and
an execution phase.

When you reach a computation you do not trust (long arithmetic, many digits, a value you want to
check), insert one tool call at exactly that point:
<tool_call>
{"name": "python", "arguments": {"code": "print(123 * 456)"}}
</tool_call>

Then continue the SAME solution from where you stopped, using the number the tool printed. Do not
restart, re-plan, or summarise the problem again after an observation.

Rules:
- At most two tool calls per problem.
- Easy mental arithmetic needs no tool call — just do it.
- Finish with the final answer in \\boxed{}.
"""

TOOL_PROMPT_VARIANTS["cot_first"] = REACT_COT_FIRST_SYSTEM_PROMPT


# S1.8（2026-11-20）：补齐 2×2 的最后一格——「干净 CoT 文字 + 注入 schema」。
# 已有三格：cot_first+schema 77.5/56.6、cot_first+无schema 78.9/61.8、纯CoT+无schema 78.2/66.2。
# 这一格用完全不提工具的 COT_SYSTEM_PROMPT，但照常把 tools= 注进模板：
#   若分数掉到 ReAct 水平（~52）→ schema 单独就能解释全部损耗；
#   若仍在 61–65 附近 → 提示词文字也占一份，等于两格各自独立起作用。
TOOL_PROMPT_VARIANTS["plain"] = COT_SYSTEM_PROMPT


# E8-P1（2026-11-26）：Day 41 的失败模式是「该不该调工具」没学会——`easy`/`big_mul`
# 的调用率仍 1.00，而默认 prompt 里那句 "Use the tool for arithmetic" 一直在推它调。
# 这个变体**不重训**，只把「什么算必须调 / 什么算不值得调」写清，用来区分：
#   若调用率能压下来 → 病根是 prompt 没给判断依据，不值 6 小时重训；
#   若压不下来 → 才轮到对称惩罚（AGENTIC_RL_SELECTIVE_PENALTY_RATIO=1.0）重训。
# 注意：这里只给**可部署**的策略文字，不注入真实家族标签（评测时也拿不到）。
_FAMILY_HINT_ADDENDUM = """
Before writing any solution, decide whether this problem needs the interpreter at all.

It needs the tool when the arithmetic is long or easy to get wrong:
- multiplying or dividing numbers that have many digits, or several multiplications chained;
- adding a long list of numbers;
- modular exponentiation or other big powers;
- the same computation repeated many times in a loop;
- any value you want to verify before you commit to it.

It does not need the tool when the whole problem is one or two small operations you can carry
out exactly in your head. In that case answer directly: an extra tool call there only costs
turns, and the observation never contains anything you did not already know.

Do not default to calling the tool. Pick deliberately, once, and then stay consistent.
"""

REACT_FAMILY_HINT_SYSTEM_PROMPT = REACT_TOOL_SYSTEM_PROMPT + _FAMILY_HINT_ADDENDUM
TOOL_PROMPT_VARIANTS["family_hint"] = REACT_FAMILY_HINT_SYSTEM_PROMPT
