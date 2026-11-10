"""把 Day 18 的 Python 沙箱包成 verl 的 ``BaseTool``（Day 29）。

## 为什么这么薄

verl 的 ``BaseTool`` 只要求三个方法：``create`` / ``execute`` / ``release``。沙箱本身
（子进程、setsid、rlimit、超时、输出截断）Day 18 已经写好并在评测里用了几十次，这里
只做「接口适配」，不重新实现隔离。

## 生命周期的坑（Day 28 读到）

``tool_agent_loop.py:472-496`` 里，``create`` 和 ``release`` 是**每次工具调用**都走一遍：

```python
instance_id, _ = await tool.create(create_kwargs=...)   # 每次调用都 create
...
finally:
    await tool.release(instance_id)                      # 同一次调用里就 release
```

所以 ``release`` 不是 rollout 收尾，不能拿它保存跨轮状态。我们选了**无状态**沙箱：
每次 ``execute`` 都是全新进程（``run_python`` 内部建临时目录、cwd/HOME 都指向那里），
``create`` 只发放一个 id 并记下这次调用的预算，``release`` 只清理记录。

无状态的代价写在 Day 30 的 system prompt 里：**每次调用变量不保留**，要一次算完。

## 返回给模型的文本

和 baseline 1 用同一个格式化函数 :func:`format_observation`——训练和评测里模型看到的
工具输出完全一致，四组对比才可比。verl 的 chat template 会再包一层 ``<tool_response>``，
多一层标签不影响语义。
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

from agentic_rl.agent.parse import format_observation
from agentic_rl.config import MAX_TOOL_OUTPUT_CHARS, SANDBOX_MEMORY_MB, SANDBOX_TIMEOUT_S
from agentic_rl.sandbox import python_exec

try:  # 云上有 verl 时用它的类型；本地单测没有 verl，用等价的轻量替身
    from verl.tools.base_tool import BaseTool  # type: ignore[import-not-found]
    from verl.tools.schemas import ToolResponse  # type: ignore[import-not-found]

    HAS_VERL = True
except Exception:  # pragma: no cover - 只在没装 verl 的本地走这条
    HAS_VERL = False

    class BaseTool:  # type: ignore[no-redef]
        """本地替身：只保留 ``__init__(config, tool_schema)`` 的形状。"""

        def __init__(self, config: dict[str, Any] | None = None, tool_schema: Any = None):
            self.config = config or {}
            self.tool_schema = tool_schema

    class ToolResponse:  # type: ignore[no-redef]
        """本地替身：verl 的 ``ToolResponse`` 只需要 ``text``（多模态用不到）。"""

        def __init__(self, text: str | None = None, **_kwargs: Any):
            self.text = text


#: OpenAI function 格式的工具声明。verl 的 ``ToolSchema.tool_schema`` 直接吃这个 dict。
PYTHON_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "python",
        "description": (
            "Run a Python snippet in an isolated process and return its output. "
            "Each call is a fresh process: variables from previous calls are NOT "
            "kept, so compute everything you need in one snippet. Use print() for "
            "output. Only the standard library is available."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python source code to execute.",
                }
            },
            "required": ["code"],
        },
    },
}


class PythonTool(BaseTool):
    """无状态 Python 工具：``execute`` 直接调 :func:`run_python`。"""

    name = "python"

    def __init__(self, config: dict[str, Any] | None = None, tool_schema: Any = None):
        super().__init__(config or {}, tool_schema or PYTHON_TOOL_SCHEMA)
        config = config or {}
        # 预算是「每个样本可以覆盖」的：数据侧通过 create_kwargs 传进来
        self.default_timeout_s = float(config.get("timeout_s", SANDBOX_TIMEOUT_S))
        self.default_memory_mb = int(config.get("memory_mb", SANDBOX_MEMORY_MB))
        self.default_max_output_chars = int(
            config.get("max_output_chars", MAX_TOOL_OUTPUT_CHARS)
        )
        self._budgets: dict[str, dict[str, Any]] = {}

    async def create(
        self, instance_id: str | None = None, create_kwargs: dict[str, Any] | None = None, **_kwargs: Any
    ) -> tuple[str, Any]:
        """登记一次即将发生的调用，返回 instance_id。"""
        instance_id = instance_id or uuid.uuid4().hex
        kwargs = create_kwargs or {}
        self._budgets[instance_id] = {
            "timeout_s": float(kwargs.get("timeout_s", self.default_timeout_s)),
            "memory_mb": int(kwargs.get("memory_mb", self.default_memory_mb)),
            "max_output_chars": int(
                kwargs.get("max_output_chars", self.default_max_output_chars)
            ),
        }
        return instance_id, ToolResponse(text="")

    async def execute(
        self,
        instance_id: str,
        parameters: dict[str, Any],
        **_kwargs: Any,
    ) -> tuple[Any, float, dict[str, Any]]:
        """跑模型给的代码，返回 ``(工具结果, 工具奖励, 额外信息)``。

        工具奖励恒为 0：Day 34 的「调用工具奖励」消融会把它改成可配置的。
        """
        code = (parameters or {}).get("code")
        if not isinstance(code, str) or not code.strip():
            return ToolResponse(text="error: missing required argument `code` (a Python string)"), 0.0, {}

        budget = self._budgets.get(instance_id, {})
        # run_python 是同步阻塞的（subprocess），丢到线程池里，别卡住 asyncio 事件循环
        result = await asyncio.to_thread(
            python_exec.run_python,
            code,
            timeout_s=budget.get("timeout_s", self.default_timeout_s),
            memory_mb=budget.get("memory_mb", self.default_memory_mb),
            max_output_chars=budget.get("max_output_chars", self.default_max_output_chars),
        )
        metadata = {
            "exit_code": result.exit_code,
            "timed_out": result.timed_out,
            "duration_s": round(result.duration_s, 3),
            "stdout_chars": len(result.stdout),
            "stderr_chars": len(result.stderr),
        }
        return ToolResponse(text=format_observation(result)), 0.0, metadata

    async def release(self, instance_id: str, **_kwargs: Any) -> None:
        """清理这次调用的预算记录（沙箱进程在 execute 里已经回收）。"""
        self._budgets.pop(instance_id, None)
