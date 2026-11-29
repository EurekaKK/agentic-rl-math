#!/usr/bin/env python3
"""用新会话启动一个命令，让它活过发起它的 shell（macOS 没有 `setsid` 命令）。

    python3 scripts/colab/launch_detached.py bash scripts/colab/watchdog_e8.sh

为什么不直接用 `nohup ... &`：宿主（工具调用、终端窗口）结束时会给**整个进程组**发信号，
`nohup` 只挡 SIGHUP，挡不住 SIGTERM/SIGKILL；`os.setsid()` 建新会话后才真正脱离。
2026-11-28 因此死了三次监控进程，改用这个脚本后稳定。
"""

from __future__ import annotations

import os
import sys


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    os.setsid()
    os.execvp(argv[1], argv[1:])
    return 0  # 不会到这里


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
