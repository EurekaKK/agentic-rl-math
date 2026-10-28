"""Python 沙箱（Day 18 实现）。

只允许执行模型生成的代码，必须限制时间、内存和输出：

- 子进程执行，超时后 kill 整个进程组，防止子进程泄漏；
- Linux 上用 ``resource.setrlimit`` 限制 ``RLIMIT_AS`` 和 ``RLIMIT_CPU``；
  macOS 上 ``RLIMIT_AS`` 的行为不同，本地测试重点验证超时、退出码和输出截断；
- stdout/stderr 截断到 ``max_output_chars``，避免把模型上下文撑爆；
- 阶段 2 先做到进程级隔离；容器级隔离（不联网、只读文件系统）留到后续。

面试时要能说清楚：为什么不能用 ``exec()`` 直接在训练进程里跑模型生成的代码。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ExecResult:
    stdout: str
    stderr: str
    exit_code: int | None
    timed_out: bool
    duration_s: float


def run_python(
    code: str,
    *,
    timeout_s: float = 5.0,
    memory_mb: int = 1024,
    max_output_chars: int = 4000,
) -> ExecResult:
    """在子进程里执行 ``code``，返回截断后的 stdout/stderr。Day 18 实现。"""
    raise NotImplementedError("Day 18：实现 run_python")
