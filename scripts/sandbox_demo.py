#!/usr/bin/env python3
"""看一眼沙箱的行为（Day 18）：跑几个典型片段，打印结果。

    .venv/bin/python scripts/sandbox_demo.py

不是单元测试，是给你肉眼确认用的：每个 case 打印退出码、耗时和最终返回给模型的内容。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl.sandbox import run_python  # noqa: E402

CASES: list[tuple[str, str, dict]] = [
    ("正常：算出答案", "print(6 * 7)", {}),
    ("死循环：0.5 秒被杀", "while True: pass", {"timeout_s": 0.5}),
    ("运行时报错：traceback 进 stderr", "print(1 / 0)", {}),
    ("超长输出：保留头尾", "print('A' + 'x' * 5000 + 'Z')", {"max_output_chars": 120}),
    (
        "后台子进程：跑完也被清掉",
        "import subprocess, sys;"
        " print(subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']).pid)",
        {"timeout_s": 1.0},
    ),
]


def main() -> None:
    for name, code, kwargs in CASES:
        result = run_python(code, **kwargs)
        print(f"## {name}")
        print(
            f"   exit_code={result.exit_code} timed_out={result.timed_out} "
            f"duration={result.duration_s:.2f}s"
        )
        stdout = result.stdout.strip().replace("\n", " ⏎ ")
        stderr = result.stderr.strip().splitlines()[-1] if result.stderr.strip() else ""
        print(f"   stdout={stdout[:120]!r}")
        if len(stdout) > 120:
            print(f"   ...tail={stdout[-60:]!r}")
        print(f"   stderr={stderr[:120]!r}")
        print()


if __name__ == "__main__":
    main()
