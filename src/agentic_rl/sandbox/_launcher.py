"""沙箱子进程的启动器：先收紧资源限制，再执行模型生成的代码。

由 ``run_python`` 这样启动::

    python -I -u -B _launcher.py main.py <memory_mb> <cpu_s> <file_bytes>

为什么把限制放在子进程内部、而不是父进程的 ``preexec_fn``：``preexec_fn`` 是在
``fork()`` 之后、``exec()`` 之前的窗口里跑 Python 代码，多线程进程里 fork 不安全
（可能死锁），而 verl 的 rollout 跑在 asyncio 事件循环里。这里改成「先正常 exec
起 Python，再由启动器自己 setrlimit」，代价是限制生效前解释器已经启动，但对
「模型生成的数学代码」够用。

所有限制都是**尽力而为**：macOS 上 ``RLIMIT_AS`` / ``RLIMIT_DATA`` 根本设不下去
（本机实测 ``setrlimit`` 直接 EINVAL，shell 的 ``ulimit -v`` 也一样），设不上就跳过；
Linux（云 GPU）上才真正生效。真正兜底的是父进程的墙钟超时。
"""

from __future__ import annotations

import resource
import runpy
import sys


def _best_effort(kind: int, soft: int) -> None:
    """把软限制压到 ``soft``，硬限制保持不动（不能再抬回去）。"""
    try:
        _, hard = resource.getrlimit(kind)
        if hard != resource.RLIM_INFINITY:
            soft = min(soft, hard)
        resource.setrlimit(kind, (soft, hard))
    except (ValueError, OSError):
        # 平台不支持或当前值已经更低：不阻断执行，父进程还有墙钟超时兜底。
        pass


def main(argv: list[str]) -> None:
    script, memory_mb, cpu_s, file_bytes = argv[0], int(argv[1]), int(argv[2]), int(argv[3])
    mem_bytes = memory_mb * 1024 * 1024

    # 墙钟超时由父进程负责；CPU 上限是兜底，防止父进程自己被挂住时子进程无限跑。
    _best_effort(resource.RLIMIT_CPU, cpu_s)
    # 地址空间 / 数据段：拦住「一次分配几个 GB」的代码（Linux 有效，macOS 跳过）。
    _best_effort(resource.RLIMIT_AS, mem_bytes)
    _best_effort(resource.RLIMIT_DATA, mem_bytes)
    # 输出文件和代码自己写的文件都不能无限大；超了这个进程会收到 EFBIG / SIGXFSZ。
    _best_effort(resource.RLIMIT_FSIZE, file_bytes)
    _best_effort(resource.RLIMIT_CORE, 0)

    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main(sys.argv[1:])
