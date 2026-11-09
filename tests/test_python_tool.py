"""``PythonTool`` 的单元测试（Day 29）。

没有装 verl 时用的是模块里的轻量替身，所以这些测试在本地就能跑；云上装了 verl 之后
同一份测试仍然有效（接口形状一致）。
"""

from __future__ import annotations

import asyncio

import pytest

from agentic_rl.tools import PYTHON_TOOL_SCHEMA, PythonTool


def run(coro):
    return asyncio.run(coro)


def test_schema_is_openai_function_format():
    fn = PYTHON_TOOL_SCHEMA["function"]
    assert fn["name"] == "python"
    assert fn["parameters"]["required"] == ["code"]
    assert fn["parameters"]["properties"]["code"]["type"] == "string"


def test_execute_runs_code_and_returns_observation():
    tool = PythonTool()

    async def scenario():
        instance_id, _ = await tool.create(create_kwargs={})
        result, reward, meta = await tool.execute(instance_id, {"code": "print(6*7)"})
        await tool.release(instance_id)
        return result, reward, meta

    result, reward, meta = run(scenario())
    assert reward == 0.0
    assert meta["exit_code"] == 0
    assert "42" in result.text
    assert "<observation>" in result.text


def test_execute_reports_errors():
    tool = PythonTool()

    async def scenario():
        instance_id, _ = await tool.create()
        result, _, meta = await tool.execute(instance_id, {"code": "1/0"})
        return result, meta

    result, meta = run(scenario())
    assert meta["exit_code"] != 0
    assert "ZeroDivisionError" in result.text


def test_execute_respects_timeout():
    tool = PythonTool({"timeout_s": 1.0})

    async def scenario():
        instance_id, _ = await tool.create()
        result, _, meta = await tool.execute(instance_id, {"code": "while True: pass"})
        return result, meta

    result, meta = run(scenario())
    assert meta["timed_out"] is True
    assert "timed_out=True" in result.text


def test_execute_truncates_long_output():
    tool = PythonTool({"max_output_chars": 200})

    async def scenario():
        instance_id, _ = await tool.create()
        result, _, meta = await tool.execute(
            instance_id, {"code": "print('x' * 5000)"}
        )
        return result, meta

    result, _ = run(scenario())
    assert len(result.text) < 2000
    assert "truncated" in result.text.lower()


def test_missing_code_returns_friendly_error():
    tool = PythonTool()

    async def scenario():
        instance_id, _ = await tool.create()
        result, _, _ = await tool.execute(instance_id, {})
        return result

    assert "missing required argument" in run(scenario()).text


def test_create_kwargs_override_budget():
    tool = PythonTool({"timeout_s": 5.0})

    async def scenario():
        instance_id, _ = await tool.create(create_kwargs={"timeout_s": 1.0})
        _, _, meta = await tool.execute(instance_id, {"code": "while True: pass"})
        return meta

    assert run(scenario())["timed_out"] is True


def test_release_is_idempotent():
    tool = PythonTool()

    async def scenario():
        instance_id, _ = await tool.create()
        await tool.release(instance_id)
        await tool.release(instance_id)  # 重复释放不应该抛错

    run(scenario())
