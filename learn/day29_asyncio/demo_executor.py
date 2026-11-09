"""演示 asyncio 事件循环 + to_thread 的时序（Day 29）。

跑三个「工具调用」，每个阻塞 1 秒：
  1. 直接在协程里做阻塞调用   → 串行，约 3 秒，事件循环被卡住
  2. 用 asyncio.to_thread      → 并发，约 1 秒，事件循环不被卡
  3. 用 gather + to_thread     → 并发，同时证明「心跳协程」还能跑
"""

from __future__ import annotations

import asyncio
import threading
import time


def blocking_tool_call(name: str, seconds: float = 1.0) -> str:
    """模拟 run_python：同步阻塞（等子进程），会占住调用它的线程。"""
    time.sleep(seconds)
    return f"{name} done in thread {threading.get_ident() % 1000}"


async def heartbeat(stop: asyncio.Event, counter: list[int]) -> None:
    """每 100ms 打一次卡：用来证明事件循环没被阻塞。"""
    while not stop.is_set():
        counter[0] += 1
        await asyncio.sleep(0.1)


async def scenario_blocking() -> float:
    start = time.perf_counter()
    for i in range(3):
        blocking_tool_call(f"tool{i}")  # 直接在协程里阻塞
    return time.perf_counter() - start


async def scenario_to_thread() -> float:
    start = time.perf_counter()
    await asyncio.gather(
        *[asyncio.to_thread(blocking_tool_call, f"tool{i}") for i in range(3)]
    )
    return time.perf_counter() - start


async def scenario_with_heartbeat() -> tuple[float, int]:
    stop, counter = asyncio.Event(), [0]
    beat = asyncio.create_task(heartbeat(stop, counter))
    start = time.perf_counter()
    await asyncio.gather(
        *[asyncio.to_thread(blocking_tool_call, f"tool{i}") for i in range(3)]
    )
    elapsed = time.perf_counter() - start
    stop.set()
    await beat
    return elapsed, counter[0]


def main() -> None:
    loop_thread = threading.get_ident()
    print(f"主线程（事件循环所在线程）: {loop_thread % 1000}")

    blocked = asyncio.run(scenario_blocking())
    print(f"1) 直接阻塞调用      : {blocked:.2f}s")

    threaded = asyncio.run(scenario_to_thread())
    print(f"2) to_thread + gather: {threaded:.2f}s")

    elapsed, beats = asyncio.run(scenario_with_heartbeat())
    print(f"3) 同样的三个调用，事件循环心跳次数: {beats} 次（约每 100ms 一次）")


if __name__ == "__main__":
    main()
