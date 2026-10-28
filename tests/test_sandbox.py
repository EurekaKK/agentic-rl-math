"""Python 沙箱的单元测试。

Day 18 实现 ``sandbox/python_exec.py`` 后，把模块级的 ``pytestmark`` 删掉。
"""

import pytest

from agentic_rl.sandbox.python_exec import run_python

pytestmark = pytest.mark.skip(reason="Day 18：实现 sandbox/python_exec.py 后删除这一行")


def test_stdout_stderr_and_exit_code():
    result = run_python("import sys; print('hi'); print('bad', file=sys.stderr); sys.exit(3)")
    assert result.stdout.strip() == "hi"
    assert "bad" in result.stderr
    assert result.exit_code == 3
    assert not result.timed_out


def test_timeout_kills_process():
    result = run_python("while True: pass", timeout_s=0.5)
    assert result.timed_out
    assert result.duration_s < 5


def test_output_is_truncated():
    result = run_python("print('x' * 10000)", max_output_chars=100)
    assert len(result.stdout) <= 100
    assert "truncated" in result.stdout.lower() or len(result.stdout) == 100


def test_memory_limit():
    result = run_python("a = bytearray(2 * 1024**3)", memory_mb=256)
    assert result.exit_code != 0 or "MemoryError" in result.stderr
