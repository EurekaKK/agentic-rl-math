"""ReAct prompt Agent（Day 19）：多轮工具调用的循环。

这里的「prompt Agent」= **不训练**，只靠 system prompt 教模型按格式调用工具，
循环由代码驱动：

```text
messages = [system(工具说明), user(题目)]
loop:
    output = chat(messages)                 # 模型生成一轮
    if 没有工具调用: 结束，从 output 里抽 \\boxed{} 作为答案
    observation = run_python(code)          # Day 18 的沙箱
    messages += [assistant(output), user(observation)]
```

三个设计点（面试会被问）：

1. **``chat`` 注入**：循环只依赖 ``Sequence[Message] -> str``，本地是 transformers，
   云上是 vLLM，测试里是写死的函数。和 Day 17 的 ``generate`` 注入同一个思路。
2. **observation 用 ``user`` 角色**：Qwen 的 chat template 对 ``tool`` 角色的支持依
   模板而异，用 ``user`` 最稳；observation 自带 ``<observation>`` 标签，模型能认出来。
3. **轮数用完不算成功**：达到 ``max_turns`` 时还在调工具，返回 ``error="max_turns"``，
   答案按最后一条输出尽力抽取。baseline 的数字里这批就是错——不许「再多给一轮试试」，
   否则和训练侧（rollout 有硬上限）不可比。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from agentic_rl.agent.parse import format_observation, parse_tool_call
from agentic_rl.prompts import REACT_SYSTEM_PROMPT
from agentic_rl.rewards.answer import extract_last_boxed
from agentic_rl.sandbox.python_exec import ExecResult, run_python

Message = dict[str, str]
ChatFn = Callable[[Sequence[Message]], str]
ToolFn = Callable[[str], ExecResult]
AnswerFn = Callable[[str], str | None]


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
    error: str | None = None  # None / "max_turns" / "empty_response"
    last_response: str | None = None


def run_react(
    question: str,
    *,
    chat: ChatFn,
    max_turns: int = 4,
    system_prompt: str = REACT_SYSTEM_PROMPT,
    execute: ToolFn = run_python,
    answer_extractor: AnswerFn = extract_last_boxed,
) -> AgentResult:
    """跑一个 ReAct 循环，返回最终答案和完整步骤。

    ``max_turns`` 是**模型调用次数**的上限。每一轮只要模型发起工具调用就会执行，
    包括最后一轮——那一轮的 observation 不会再回给模型（白跑一次，但逻辑简单）。
    所以 4 轮最多 4 次工具调用；达到上限还在调工具时返回 ``error="max_turns"``。
    代码报错后继续循环，错误信息通过 observation 回给模型。
    """
    messages: list[Message] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    steps: list[Step] = []
    last_response = ""

    for turn in range(1, max_turns + 1):
        last_response = chat(messages)
        messages.append({"role": "assistant", "content": last_response})

        call = parse_tool_call(last_response)
        if call is None:
            return AgentResult(
                final_answer=answer_extractor(last_response),
                steps=steps,
                num_tool_calls=len(steps),
                num_turns=turn,
                error=None if last_response.strip() else "empty_response",
                last_response=last_response,
            )

        observation = format_observation(execute(call.code))
        steps.append(Step(thought=call.thought, code=call.code, observation=observation))
        messages.append({"role": "user", "content": observation})

    return AgentResult(
        final_answer=answer_extractor(last_response),
        steps=steps,
        num_tool_calls=len(steps),
        num_turns=max_turns,
        error="max_turns",
        last_response=last_response,
    )
