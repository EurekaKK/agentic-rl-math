"""解析模型输出里的工具调用（Day 19）。

训练侧（verl，Day 29）用的是 Qwen 原生的 ``<tool_call>`` JSON 格式，所以 prompt Agent
（baseline 1）也按这个格式要求模型，四组对比才是同一个工具接口。

但 prompt-only 的小模型经常写不出合法 JSON，所以解析器是**宽松**的，按优先级试三种：

1. ``<tool_call>{"name": "python", "arguments": {"code": "..."}}</tool_call>``；
2. ``<tool_call>`` 里套一个 ```python 代码块；
3. 整段输出里任意一个 ```python 代码块（0.5B 冒烟时会走到这里）。

宽松解析只影响 baseline 能不能用上工具，不影响训练侧的格式；笔记里记下这一点，
免得以后拿 baseline 的数字说事时被问住。

observation 的格式也在这里定：``<observation>`` 包住退出码和 stdout/stderr，
超时用 ``timed_out=True`` 单独标记——「代码报错」和「跑太慢被杀」是两种失败，
模型要能区分才能学会修正。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from agentic_rl.sandbox.python_exec import ExecResult

_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)
# JSON 里 code 的兜底：模型把换行直接写进了字符串（JSON 非法），正则抠出来自己反转义。
_CODE_FIELD_RE = re.compile(r'"code"\s*:\s*"(.*?)"\s*[,}]', re.DOTALL)
_OBS_HEADER_RE = re.compile(r"<observation>\s*python (?:exit_code=(-?\d+)|timed_out=True)")


@dataclass(frozen=True)
class ToolCall:
    code: str
    thought: str  # 工具调用之前的文字，只用于展示和案例分析


def parse_tool_call(text: str) -> ToolCall | None:
    """从模型输出里抽一个工具调用；没有就返回 ``None``（视为最终回答）。"""
    for match in _TOOL_CALL_RE.finditer(text):
        block = match.group(1)
        code = _code_from_json(block)
        if code is None:
            code = _code_from_block(block)
        if code and code.strip():
            return ToolCall(code=code, thought=text[: match.start()].strip())

    code = _code_from_block(text)
    if code and code.strip():
        return ToolCall(code=code, thought=_CODE_BLOCK_RE.sub("", text).strip())
    return None


def format_observation(result: ExecResult) -> str:
    """把执行结果拼成给模型看的一段 observation。"""
    if result.timed_out:
        header = f"python timed_out=True duration={result.duration_s:.2f}s"
    else:
        header = f"python exit_code={result.exit_code} duration={result.duration_s:.2f}s"
    stdout = result.stdout.rstrip() or "(empty)"
    stderr = result.stderr.rstrip() or "(empty)"
    return f"<observation>\n{header}\nstdout:\n{stdout}\nstderr:\n{stderr}\n</observation>"


def extract_tool_outcomes(output: str) -> list[bool]:
    """按出现顺序返回每次真实工具执行的成败（True 成功 / False 失败或超时）。

    只认 ``<observation>`` 头里的 ``python exit_code=`` / ``timed_out=True``，
    并跳过落在 ``<tool_call>...</tool_call>`` 块里的同名字符串。
    """
    spans = [match.span() for match in _TOOL_CALL_RE.finditer(output)]
    outcomes: list[bool] = []
    for match in _OBS_HEADER_RE.finditer(output):
        if any(start <= match.start() < end for start, end in spans):
            continue
        outcomes.append(match.group(1) == "0")
    return outcomes


def _code_from_json(block: str) -> str | None:
    """解析 ``<tool_call>`` 里的 JSON。先严格解析，失败再用正则兜底。"""
    try:
        data = json.loads(block.strip())
    except json.JSONDecodeError:
        data = None

    if isinstance(data, dict):
        arguments = data.get("arguments")
        if isinstance(arguments, dict) and isinstance(arguments.get("code"), str):
            return arguments["code"]
        if isinstance(arguments, str):
            return arguments
        if isinstance(data.get("code"), str):
            return data["code"]

    match = _CODE_FIELD_RE.search(block)
    if match:
        raw = match.group(1)
        return raw.replace('\\"', '"').replace("\\n", "\n").replace("\\t", "\t")
    return None


def _code_from_block(text: str) -> str | None:
    match = _CODE_BLOCK_RE.search(text)
    return match.group(1) if match else None
