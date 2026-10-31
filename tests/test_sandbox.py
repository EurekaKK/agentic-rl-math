"""Python 沙箱的单元测试（Day 18）。

本机能测的：超时杀进程组（包括孙进程）、退出码、stdout/stderr 分离、输出截断
（保留头尾）、临时目录和环境变量隔离。内存上限只能在 Linux 上测——macOS 上
``setrlimit`` 设 ``RLIMIT_AS``/``RLIMIT_DATA`` 直接 EINVAL（同一进程里其他资源都能改）。
"""

from __future__ import annotations

import os
import textwrap
import time
from pathlib import Path

import pytest

from agentic_rl.sandbox.python_exec import run_python


def test_stdout_stderr_and_exit_code():
    result = run_python("import sys; print('hi'); print('bad', file=sys.stderr); sys.exit(3)")
    assert result.stdout.strip() == "hi"
    assert "bad" in result.stderr
    assert result.exit_code == 3
    assert not result.timed_out


def test_timeout_kills_process():
    result = run_python("while True: pass", timeout_s=0.5)
    assert result.timed_out
    assert result.exit_code is None
    assert result.duration_s < 5


def test_output_is_truncated():
    result = run_python("print('x' * 10000)", max_output_chars=100)
    assert len(result.stdout) <= 100
    assert "truncated" in result.stdout.lower() or len(result.stdout) == 100


def test_truncation_keeps_both_ends():
    result = run_python("print('A' + 'x' * 5000 + 'Z')", max_output_chars=200)
    assert len(result.stdout) <= 200
    assert result.stdout.startswith("A")
    assert result.stdout.rstrip().endswith("Z")
    assert "truncated" in result.stdout


def test_long_traceback_keeps_the_tail():
    """几千字符的 traceback（sympy 报错那种）：异常行在末尾，不能被截断切掉。"""
    result = run_python("raise ValueError('boom: ' + 'y' * 3000)", max_output_chars=600)
    assert len(result.stderr) <= 600
    assert result.stderr.startswith("Traceback")
    assert "truncated" in result.stderr
    assert result.stderr.rstrip().endswith("y")


def test_traceback_goes_to_stderr():
    result = run_python("print(1 / 0)")
    assert result.exit_code != 0
    assert "ZeroDivisionError" in result.stderr
    assert result.stdout == ""


def test_unicode_output_is_not_mangled():
    result = run_python("print('答案：42')")
    assert result.stdout.strip() == "答案：42"


def test_runs_in_a_temp_dir_that_is_cleaned_up():
    result = run_python(
        "import os, pathlib;"
        " pathlib.Path('note.txt').write_text('1');"
        " print(os.getcwd())"
    )
    cwd = Path(result.stdout.strip())
    assert cwd.name.startswith("sandbox-")
    assert not cwd.exists(), "临时目录应该随工具调用结束一起删掉"


def test_env_is_scrubbed(monkeypatch):
    monkeypatch.setenv("AGENTIC_RL_SECRET", "s3cr3t")
    result = run_python(
        "import os; print(os.environ.get('AGENTIC_RL_SECRET'), os.environ['HOME'])"
    )
    secret, home = result.stdout.split()
    assert secret == "None", "父进程的环境变量不该被模型代码读到"
    assert Path(home).name.startswith("sandbox-")


def test_timeout_kills_grandchildren():
    """只 kill 父进程的话，Popen 出来的孙进程会活下来 —— 这条测试钉住进程组清理。"""
    code = textwrap.dedent(
        """
        import subprocess, sys, time
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        print(child.pid, flush=True)
        time.sleep(30)
        """
    )
    result = run_python(code, timeout_s=1.0)
    assert result.timed_out
    _assert_process_gone(int(result.stdout.split()[0]))


def test_background_child_is_killed_after_normal_exit():
    code = (
        "import subprocess, sys;"
        " child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']);"
        " print(child.pid, flush=True)"
    )
    result = run_python(code, timeout_s=5.0)
    assert not result.timed_out
    assert result.exit_code == 0
    _assert_process_gone(int(result.stdout.split()[0]))


@pytest.mark.skipif(
    os.uname().sysname != "Linux",
    reason="macOS 上 setrlimit(RLIMIT_AS/RLIMIT_DATA) 直接 EINVAL，内存上限只在 Linux 生效",
)
def test_memory_limit():
    result = run_python("a = bytearray(2 * 1024**3)", memory_mb=256)
    assert result.exit_code != 0 or "MemoryError" in result.stderr


def _assert_process_gone(pid: int, timeout_s: float = 5.0) -> None:
    """轮询等进程消失：刚被 SIGKILL 的进程要等系统回收，可能短暂还是僵尸。"""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    pytest.fail(f"进程 {pid} 在沙箱结束后仍然活着")
