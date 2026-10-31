"""Python 沙箱（Day 18）：在子进程里执行模型生成的代码。

模型的代码是**不可信输入**，不能用 ``exec()`` 直接跑在训练进程里：一段死循环能让
rollout 卡住，一次 ``os._exit`` 能带走整个训练进程，一句 ``open('~/.netrc').read()``
能读走密钥。所以这里做成独立子进程，限制时间、内存、输出和文件大小。

五个实现要点：

1. **子进程 + 独立会话**：``start_new_session=True`` 让子进程成为新进程组的组长，
   超时后 ``killpg`` 一次杀掉它和它 fork 出来的所有进程。只 kill 父进程的话，
   代码里 ``subprocess.Popen`` 出来的孙进程会变成孤儿继续跑。
2. **限制在子进程内部设置**（``_launcher.py``），不用父进程的 ``preexec_fn``：
   ``preexec_fn`` 在多线程进程里 fork 不安全，而 verl 的 rollout 跑在 asyncio 里。
3. **输出写文件而不是管道**：父进程不读管道的话，子进程写满 64KB 就会阻塞；
   而「无限打印」的程序又能把父进程内存吃光。输出落盘 + ``RLIMIT_FSIZE`` 由内核兜底，
   父进程只读回头部和尾部各一段（``max_output_chars``）拼进模型上下文。
4. **截断保留头尾，不是只留开头**：异常行在 traceback 末尾，最终答案也常在输出末尾，
   只留开头会把最需要的信息切掉。尾部占 2/3 的配额，开头占 1/3。
5. **内存限制在 macOS 上不生效**：本机实测 ``setrlimit(RLIMIT_AS/RLIMIT_DATA)`` 直接
   报 EINVAL，而同一个进程里 ``NOFILE``/``NPROC``/``FSIZE``/``CPU``/``STACK`` 都能改，
   说明是 Darwin 不支持这两个资源，不是环境限制。所以本地测试只验证超时、退出码、
   截断和进程组清理，Linux（云 GPU）上才真正限内存。

还**没有**做的：网络隔离、文件系统只读、fork bomb 防护（``RLIMIT_NPROC`` 在 macOS 上
是整用户生效的，设了会把父进程一起锁死）。现在只有进程级隔离，靠「云上只跑自己的代码、
机器上没有别人的凭据」兜底；要不要上容器级隔离，等 Day 29 接 verl 时按需再定。

面试要能说清楚：为什么不能直接 ``exec()`` 模型生成的代码，以及这里每一层限制拦的是什么。
"""

from __future__ import annotations

import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from agentic_rl.config import (
    MAX_TOOL_OUTPUT_CHARS,
    SANDBOX_MEMORY_MB,
    SANDBOX_TIMEOUT_S,
)

# 启动器是仓库里的真实文件（不是内嵌字符串），出错时的 traceback 更可读。
_LAUNCHER = Path(__file__).with_name("_launcher.py")

# 输出文件的上限，只为了防止「无限打印」写满磁盘；给模型看的内容另由 max_output_chars 截断。
_OUTPUT_FILE_BYTES = 1 << 20


@dataclass(frozen=True)
class ExecResult:
    stdout: str
    stderr: str
    exit_code: int | None  # 超时被杀时为 None，和真的返回 -9 区分开
    timed_out: bool
    duration_s: float


def run_python(
    code: str,
    *,
    timeout_s: float = SANDBOX_TIMEOUT_S,
    memory_mb: int = SANDBOX_MEMORY_MB,
    max_output_chars: int = MAX_TOOL_OUTPUT_CHARS,
) -> ExecResult:
    """在子进程里执行 ``code``，返回截断后的 stdout/stderr 和退出状态。

    三个预算的默认值来自 ``config.py``，评测和 rollout 共用同一套。

    - ``code`` 写进临时目录里的 ``main.py``，子进程的 cwd 和 HOME 都指向这个临时目录，
      所以代码写的文件跑完就被删掉，也读不到真正的 home 目录；
    - 环境变量只传 ``PATH`` / ``HOME`` / ``TMPDIR`` / ``LANG``：父进程身上的
      ``HF_TOKEN`` 之类的凭据不会被模型代码 ``os.environ`` 读走；
    - ``timeout_s`` 是墙钟上限；``memory_mb`` 在 Linux 上生效，macOS 上跳过。
    """
    cpu_s = max(1, math.ceil(timeout_s) + 1)

    with tempfile.TemporaryDirectory(prefix="sandbox-") as tmp:
        tmp_dir = Path(tmp)
        script = tmp_dir / "main.py"
        script.write_text(code, encoding="utf-8")

        out_path = tmp_dir / "stdout.txt"
        err_path = tmp_dir / "stderr.txt"
        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": tmp,
            "TMPDIR": tmp,
            "LANG": "C.UTF-8",
        }
        # -I：隔离模式，不读 PYTHON* 环境变量、不把 cwd 加进 sys.path；
        # -u：不缓冲，进程被 SIGKILL 时已经写出的内容不会丢在缓冲区里；
        # -X utf8：输出固定 UTF-8，中文不乱码。
        cmd = [
            sys.executable,
            "-I",
            "-u",
            "-B",
            "-X",
            "utf8",
            str(_LAUNCHER),
            str(script),
            str(memory_mb),
            str(cpu_s),
            str(_OUTPUT_FILE_BYTES),
        ]

        start = time.monotonic()
        with out_path.open("wb") as out_file, err_path.open("wb") as err_file:
            proc = subprocess.Popen(
                cmd,
                cwd=tmp,
                env=env,
                stdin=subprocess.DEVNULL,  # 代码里 input() 直接 EOF，不会挂住
                stdout=out_file,
                stderr=err_file,
                start_new_session=True,
            )
            timed_out = _wait_or_kill(proc, timeout_s)
        duration_s = time.monotonic() - start

        return ExecResult(
            stdout=_read_truncated(out_path, max_output_chars),
            stderr=_read_truncated(err_path, max_output_chars),
            exit_code=None if timed_out else proc.returncode,
            timed_out=timed_out,
            duration_s=duration_s,
        )


def _wait_or_kill(proc: subprocess.Popen, timeout_s: float) -> bool:
    """等子进程退出；超时就杀整个进程组。返回是否超时。"""
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        _kill_process_group(proc)
        proc.wait()
        return True

    # 正常退出后也清一次：代码可能把子进程丢到后台，它们不该活过这一次工具调用。
    _kill_process_group(proc)
    return False


def _kill_process_group(proc: subprocess.Popen) -> None:
    """SIGKILL 整个进程组。``start_new_session=True`` 保证 pgid == pid。

    组长已经被回收时，只要组里还有活着的成员，``killpg`` 依然找得到它们；
    组已经空了则抛 ``ProcessLookupError``，忽略即可。
    """
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _read_truncated(path: Path, limit: int) -> str:
    """读回输出文件并截断。非 UTF-8 字节（比如被砍在半个汉字上）替换掉，不抛异常。"""
    return _truncate(path.read_bytes().decode("utf-8", errors="replace"), limit)


def _truncate(text: str, limit: int, *, head_ratio: float = 1 / 3) -> str:
    """保留开头和结尾、掐掉中间，总长度不超过 ``limit``。

    只留开头会切掉最需要的东西：traceback 的异常行在末尾，程序算出的答案也常在末尾。
    所以尾部拿大头（2/3），开头留一点用来定位是哪段代码出的问题。
    """
    if len(text) <= limit:
        return text
    marker = f"\n...[truncated {len(text)} chars]...\n"
    if len(marker) >= limit:
        return text[:limit]
    budget = limit - len(marker)
    head_chars = int(budget * head_ratio)
    tail_chars = budget - head_chars
    return text[:head_chars] + marker + text[-tail_chars:]
