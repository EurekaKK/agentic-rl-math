"""prompt 渲染的单元测试（Day 20）。

重点是工具 schema 走 ``tools=`` 参数，以及模板不认某些参数时的退化顺序。
不需要模型：假 tokenizer 只记录收到的 kwargs。
"""

from __future__ import annotations

from agentic_rl.agent.render import PYTHON_TOOL, build_render


class FakeTokenizer:
    """只认 ``accept`` 里的参数，其余抛 TypeError（模拟 Qwen2.5 / 旧模板）。"""

    def __init__(self, accept: tuple[str, ...] = ("enable_thinking", "tools")) -> None:
        self.accept = set(accept)
        self.calls: list[dict] = []

    def apply_chat_template(self, messages, **kwargs) -> str:
        self.calls.append(kwargs)
        for key in ("enable_thinking", "tools"):
            if key in kwargs and key not in self.accept:
                raise TypeError(f"unexpected keyword argument {key!r}")
        return "<prompt>"


def test_passes_tool_schema_and_thinking_flag():
    tokenizer = FakeTokenizer()
    prompt = build_render(tokenizer)([{"role": "user", "content": "hi"}])

    assert prompt == "<prompt>"
    kwargs = tokenizer.calls[0]
    assert kwargs["tools"][0]["function"]["name"] == "python"
    assert kwargs["enable_thinking"] is False
    assert kwargs["add_generation_prompt"] is True


def test_falls_back_when_template_lacks_enable_thinking():
    tokenizer = FakeTokenizer(accept=("tools",))
    build_render(tokenizer)([{"role": "user", "content": "hi"}])

    assert len(tokenizer.calls) == 2
    assert "enable_thinking" not in tokenizer.calls[1]
    assert "tools" in tokenizer.calls[1]


def test_falls_back_when_template_lacks_tools():
    tokenizer = FakeTokenizer(accept=())
    build_render(tokenizer)([{"role": "user", "content": "hi"}])

    assert len(tokenizer.calls) == 3
    assert "tools" not in tokenizer.calls[2]
    assert "enable_thinking" not in tokenizer.calls[2]


def test_tools_none_is_not_passed():
    tokenizer = FakeTokenizer()
    build_render(tokenizer, tools=None)([{"role": "user", "content": "hi"}])

    assert "tools" not in tokenizer.calls[0]


def test_accepts_sequence_of_tools():
    tokenizer = FakeTokenizer()
    build_render(tokenizer, tools=[PYTHON_TOOL])([{"role": "user", "content": "hi"}])

    assert tokenizer.calls[0]["tools"][0]["function"]["name"] == "python"
