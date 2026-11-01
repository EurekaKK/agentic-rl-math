"""ReAct 循环和工具调用解析的单元测试（Day 19）。

不需要模型：``chat`` 是写死的函数，``execute`` 既能注入假的，也能用 Day 18 的真沙箱。
"""

from __future__ import annotations

import json

from agentic_rl.agent.parse import format_observation, parse_tool_call
from agentic_rl.agent.react import run_react
from agentic_rl.sandbox.python_exec import ExecResult


def _tool_call(code: str) -> str:
    payload = json.dumps({"name": "python", "arguments": {"code": code}})
    return f"Let me compute that.\n<tool_call>\n{payload}\n</tool_call>"


class ScriptedChat:
    """按顺序返回预设输出，同时记下每一轮收到的 messages。"""

    def __init__(self, outputs: list[str]) -> None:
        self.outputs = list(outputs)
        self.calls: list[list[dict[str, str]]] = []

    def __call__(self, messages):
        self.calls.append([dict(m) for m in messages])
        return self.outputs.pop(0)


# ---------- 解析 ----------


def test_parse_canonical_tool_call():
    call = parse_tool_call(_tool_call("print(6 * 7)"))
    assert call is not None
    assert call.code == "print(6 * 7)"
    assert call.thought == "Let me compute that."


def test_parse_tool_call_with_fenced_code_inside():
    text = '<tool_call>\n```python\nprint(1 + 1)\n```\n</tool_call>'
    call = parse_tool_call(text)
    assert call is not None and call.code.strip() == "print(1 + 1)"


def test_parse_plain_fenced_block_fallback():
    """0.5B 很可能不按 JSON 输出，只写代码块；兜底要接住。"""
    text = "I will use Python:\n```python\nprint(2 ** 10)\n```"
    call = parse_tool_call(text)
    assert call is not None and call.code.strip() == "print(2 ** 10)"


def test_parse_json_with_literal_newlines():
    """模型把换行直接写进 JSON 字符串（非法 JSON），正则兜底要能救回来。"""
    text = '<tool_call>{"name": "python", "arguments": {"code": "x = 1\nprint(x)"}}</tool_call>'
    call = parse_tool_call(text)
    assert call is not None
    assert call.code == "x = 1\nprint(x)"


def test_parse_returns_none_for_final_answer():
    assert parse_tool_call("So the answer is \\boxed{42}.") is None


def test_parse_empty_code_is_not_a_call():
    assert parse_tool_call('<tool_call>{"name": "python", "arguments": {"code": ""}}</tool_call>') is None


# ---------- observation ----------


def test_format_observation_success():
    result = ExecResult(stdout="42\n", stderr="", exit_code=0, timed_out=False, duration_s=0.04)
    text = format_observation(result)
    assert text.startswith("<observation>") and text.endswith("</observation>")
    assert "exit_code=0" in text and "42" in text
    assert "stderr:\n(empty)" in text


def test_format_observation_timeout_is_explicit():
    result = ExecResult(stdout="", stderr="", exit_code=None, timed_out=True, duration_s=5.0)
    text = format_observation(result)
    assert "timed_out=True" in text
    assert "exit_code" not in text


# ---------- 循环 ----------


def test_one_tool_call_then_answer():
    chat = ScriptedChat([_tool_call("print(6 * 7)"), "The answer is \\boxed{42}."])
    result = run_react("What is 6 * 7?", chat=chat, max_turns=3)

    assert result.final_answer == "42"
    assert result.num_turns == 2
    assert result.num_tool_calls == 1
    assert result.error is None
    assert len(result.steps) == 1

    # 第二轮模型看到的是 [system, user(题), assistant(代码), user(observation)]
    second_call = chat.calls[1]
    assert [m["role"] for m in second_call] == ["system", "user", "assistant", "user"]
    assert "<observation>" in second_call[-1]["content"]
    assert "42" in second_call[-1]["content"]


def test_no_tool_call_is_a_single_turn():
    chat = ScriptedChat(["直接回答：\\boxed{7}。"])
    result = run_react("1+6=?", chat=chat, max_turns=4)
    assert result.final_answer == "7"
    assert result.num_turns == 1
    assert result.num_tool_calls == 0
    assert len(chat.calls) == 1


def test_max_turns_is_reported_as_error():
    chat = ScriptedChat([_tool_call("print(1)"), _tool_call("print(2)"), _tool_call("print(3)")])
    result = run_react("loop forever", chat=chat, max_turns=2)
    assert result.error == "max_turns"
    assert result.num_turns == 2
    assert result.num_tool_calls == 2
    assert result.final_answer is None


def test_empty_response_is_reported():
    chat = ScriptedChat([""])
    result = run_react("anything", chat=chat, max_turns=2)
    assert result.error == "empty_response"
    assert result.final_answer is None


def test_react_with_real_sandbox():
    chat = ScriptedChat([_tool_call("print(123 * 456)"), "答案是 \\boxed{56088}"])
    result = run_react("123 * 456?", chat=chat, max_turns=3)
    assert "56088" in result.steps[0].observation
    assert result.final_answer == "56088"


def test_error_feedback_reaches_the_model():
    chat = ScriptedChat([_tool_call("print(1/0)"), "修好了：\\boxed{1}"])
    result = run_react("1/0?", chat=chat, max_turns=3)
    assert "ZeroDivisionError" in result.steps[0].observation
    assert "ZeroDivisionError" in chat.calls[1][-1]["content"]
    assert result.final_answer == "1"
