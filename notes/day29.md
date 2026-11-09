# Day 29：把沙箱接进 verl 的工具接口

目标：Day 18 的 `run_python` 已经能安全执行不可信代码，今天把它包成 verl 的 `BaseTool`，
让多轮 rollout 能调用它。

## 产出

| 文件 | 内容 |
|---|---|
| `src/agentic_rl/tools/python_tool.py` | `PythonTool`（create/execute/release）+ `PYTHON_TOOL_SCHEMA` |
| `tests/test_python_tool.py` | 8 个测试：正常、报错、超时、截断、缺参、预算覆盖、重复释放、schema 形状 |
| `learn/day29_asyncio/demo_executor.py` | 实测「协程里直接阻塞」vs「`to_thread` 并发」 |

## 四个设计决定

1. **薄适配，不重写隔离**：`execute` 直接调 `run_python`，子进程 / setsid / rlimit / 超时 /
   截断这些 Day 18 已完成并在评测里用了很多次的逻辑一行没动。
2. **`asyncio.to_thread` 包一层**：`run_python` 同步阻塞，直接用会卡死事件循环
   （rollout 的所有样本共用一个循环）。
3. **工具奖励先恒为 0**：`execute` 返回 `(ToolResponse, 0.0, metadata)`。中间那个 0.0 是
   Day 34「调用工具奖励」消融的插入点，先留出接口。
4. **返回文本和 baseline 1 逐字一致**：复用 `format_observation`，verl 的 chat template 会再包一层
   `<tool_response>`，但不影响语义；训练和评测看到同样的文本，四组对比才可比。

## 重要发现：create/release 是「每次调用」而不是「每轮 rollout」

`tool_agent_loop.py:472-496`：

```python
tool = active_tools[tool_name]                         # 工具实例全程一份
instance_id, _ = await tool.create(create_kwargs=...)  # 每次调用都 create
try:
    ... await tool.execute(instance_id, tool_args, agent_data=agent_data)
finally:
    if tool and instance_id:
        await tool.release(instance_id)                # 同一次调用里就 release
```

后果：**有状态工具不能靠 `release` 收尾**。第 1 轮 `x = 5` 的 instance 在 `release` 时就没了，
第 2 轮 `create` 出来的是新实例。想跨轮保留只能把会话放进 `agent_data.extra_fields`
（verl 的 `AgentData` 注释明确说工具可以这么用）。

所以我们选**无状态**：每次调用全新进程，`create` 只记预算，`release` 只清记录。
代价要写进 Day 30 的 system prompt：**每次调用变量不保留，要一次算完**。

## asyncio 的执行时序（实测）

`learn/day29_asyncio/demo_executor.py` 跑三个各阻塞 1 秒的「工具调用」：

```text
1) 直接在协程里阻塞调用  : 3.01s   ← 串行，事件循环卡死
2) to_thread + gather    : 1.01s   ← 并发
3) 工具跑时的心跳协程     : 打点 10 次（每秒 10 次，没被卡）
```

三层结构：

```text
① 事件循环线程（每 worker 进程一个）——所有 rollout 协程都在这一个线程
② ThreadPoolExecutor 工作线程——asyncio.to_thread 把阻塞调用丢进来
③ 沙箱子进程——subprocess.Popen(start_new_session=True) 真正执行代码
```

同步机制：协程 `await asyncio.to_thread(...)` → `loop.run_in_executor(None, func)`；
线程完成后 `concurrent.futures.Future.set_result` 触发回调，
回调里用 **`loop.call_soon_threadsafe()`** 把「恢复协程」排进事件循环。
`proc.wait()` 是 C 层等待、会释放 GIL，所以多个线程是真正并行等待，不是轮流跑字节码。

两个实际限制：

- 默认线程池 `min(32, cpu_count + 4)`，同时进行的 `run_python` 超过就排队；
  要根治得改成 `asyncio.create_subprocess_exec`（真异步，不受线程数限制）。
- 超时判断在 executor 线程里做（`proc.wait(timeout=...)` 超时后 `killpg`），不阻塞事件循环。

## 面试要能说清

1. 为什么不能直接在协程里调 `run_python`？（阻塞唯一的事件循环 → 所有样本一起卡住）
2. `asyncio.gather` 是不是多线程？（不是，它只是并发 await；真正并行要 `to_thread` 或子进程）
3. 工具返回的 token 为什么不参与 loss？（不是模型生成的，`continuous_token.py:393` 把插入 token 的 mask 置 0）

## 明天（Day 30）

1. verl 工具配置 YAML：`tools: [{class_name, config, tool_schema}]` 指向 `PythonTool`；
2. 工具版数据：`extra_info.tools_kwargs` 带超时/内存；
3. 工具版 system prompt：写明「每次调用独立进程、变量不保留」。
之后周末（Day 31）开机器冒烟，重点验工具 token 的 mask。
