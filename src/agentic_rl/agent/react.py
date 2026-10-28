"""ReAct prompt Agent（Day 19 实现）。

多轮循环：

1. 把 system prompt、题目、历史步骤拼成 messages；
2. 调模型，得到一段输出；
3. 解析输出里的工具调用（Python 代码）；
4. 用 :mod:`agentic_rl.sandbox.python_exec` 执行，把 observation 拼回 messages；
5. 直到模型给出最终答案，或达到 ``max_turns``。

Day 19 要在本地用 Qwen3-1.7B（MPS）跑几道 GSM8K，重点不是准确率，而是：
- 模型能不能稳定按格式输出工具调用；
- 代码报错后能不能根据 stderr 修正；
- 轮数上限和上下文长度怎么控制。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

Message = dict[str, str]
ChatFn = Callable[[Sequence[Message]], str]


@dataclass(frozen=True)
class Step:
    thought: str
    code: str
    observation: str


@dataclass
class AgentResult:
    final_answer: str | None
    steps: list[Step] = field(default_factory=list)
    num_tool_calls: int = 0
    num_turns: int = 0
    error: str | None = None


def run_react(
    question: str,
    *,
    chat: ChatFn,
    max_turns: int = 4,
) -> AgentResult:
    """跑一个 ReAct 循环。Day 19 实现。"""
    raise NotImplementedError("Day 19：实现 run_react")
