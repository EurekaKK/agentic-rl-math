# Day 28：读 verl 的多轮工具调用

今天不写代码，只读源码，目标是回答三个问题：

1. verl 怎么把「模型输出 → 调用工具 → 把结果喂回去」串成一个 rollout？
2. 工具返回的 token 为什么不会参与 loss，代码在哪一行？
3. 我们的 Python 沙箱要满足什么接口，才能直接接进 verl？

源码已拉到 `third_party/verl-read/multiturn/`（`bash learn/day28_multiturn/fetch_verl.sh` 可重拉）。

## 一、四层结构

```text
AgentLoopManager          负责把一批 prompt 分发给 worker
  └─ AgentLoopBase        rollout 的通用接口（build/run/…）
       ├─ SingleTurnAgentLoop    一次生成就结束（我们 Day 24 用的就是它）
       └─ ToolAgentLoop          多轮：生成 → 解析工具调用 → 执行 → 拼回上下文
            └─ BaseTool          工具本体（create / execute / release）
```

对应文件：

| 层 | 文件 | 关键位置 |
|---|---|---|
| 循环骨架 | `agent_loop.py` | `ct_merge_context_msg`（:389）把新消息拼进 token 序列 |
| 多轮循环 | `tool_agent_loop.py` | `run()` 的状态机（:131）、`_handle_processing_tools_state`（:310） |
| 工具接口 | `base_tool.py` | `create`（:46）、`execute`（:62）、`release`（:87） |
| 工具数据结构 | `tool_schemas.py` | `ToolResponse`（:98）：text / image / video |
| 工具注册 | `tool_registry.py` | 按名字找工具类 |

## 二、状态机：和我们手写的 ReAct 一一对应

`tool_agent_loop.py:48` 定义了四个状态：

```python
PENDING → GENERATING → PROCESSING_TOOLS → GENERATING → … → TERMINATED
```

| verl 状态 | 干的事 | Day 19 手写 `run_react` 的对应 |
|---|---|---|
| PENDING | 把 chat template 渲染成 prompt（带上 tool schema） | `build_render(...)` |
| GENERATING | 调 vLLM 生成，遇到工具调用就停下 | `chat(messages)` |
| PROCESSING_TOOLS | 并发执行工具（`asyncio.gather`，:321），把结果包成 `{"role": "tool", ...}`（:348） | `execute(code)` + `format_observation` |
| TERMINATED | 轮数用完 / 长度超限（:394） | `error="max_turns"` |

**差别在哪**：我们是同步、单样例、手写消息拼接；verl 是异步、批量化，而且拼接走
`continuous_token.merge_context_tokens`——它不重新渲染整个对话，只把新增部分接在已有 token 后面。

## 三、工具 token 为什么不进 loss（Day 31 要验的那一行）

`continuous_token.py:365` 的 `align_response_metadata`：

```python
inserted_token_count = len(merge_result.inserted_token_ids)
aligned_mask += [0] * inserted_token_count      # ← 工具返回的 token mask 全 0
```

也就是说：**每轮新插入的边界 token 和工具返回内容，mask 都是 0**；只有模型自己生成的
assistant token 才可能 mask=1。这就是「工具返回不参与 loss」的实现位置。

对照记忆：Day 22 里 verl 的 `naive.py:153` 把 reward 写在最后一个有效 token 上；
这里是同一个思路——**用 mask 决定谁参与训练**。

## 四、工具接口（我们要实现的东西）

```python
class BaseTool:
    async def create(self, instance_id=None, **kwargs) -> tuple[str, ToolResponse]   # 每次 rollout 开始时建会话
    async def execute(self, instance_id, parameters: dict, **kwargs) -> tuple[ToolResponse, float, dict]  # 执行
    async def release(self, instance_id, **kwargs) -> None                              # 收尾，释放资源
```

`execute` 返回三个值：**工具结果、可选的工具奖励、额外信息**（`tool_rewards` 会单独记在
`AgentData.tool_rewards`，Day 34 的「调用工具奖励」消融就挂在这）。

我们要写的 `PythonTool`：`create` 建临时目录/会话，`execute` 调 Day 18 的 `run_python`
（subprocess + setsid + rlimit），`release` 清理。沙箱逻辑已经写好，只是换一层壳。

## 五、数据格式

每道题除了 prompt，还要在 `extra_info` 里说明工具参数（`prep_gsm8k_multiturn.py:90`）：

```python
"extra_info": {
    "need_tools_kwargs": True,
    "tools_kwargs": {"python": {"create_kwargs": {...}}},   # 每个工具的初始化参数
}
```

`tool_selection` 还能按样本裁剪可用工具（`tool_agent_loop.py:158`）。

## 六、配置项

```yaml
actor_rollout_ref:
  rollout:
    multi_turn:
      format: hermes            # 工具调用解析格式（Qwen 用 hermes）
      max_user_turns: ?
      max_assistant_turns: ?    # 我们对应 max_turns=4
      max_parallel_calls: ?     # 一次生成多个工具调用时并发几个
      max_tool_response_length: ?  # 工具输出截断，对应我们的 MAX_TOOL_OUTPUT_CHARS
      tool_response_truncate_side: ?
```

## 七、阅读顺序（约 90 分钟）

| 顺序 | 读什么 | 时间 | 要带走的东西 |
|---|---|---|---|
| 1 | `doc_multiturn.rst` | 15 min | 整体流程和配置长什么样 |
| 2 | `tool_agent_loop.py:131-215`（`run`） | 20 min | 状态机怎么驱动 |
| 3 | `tool_agent_loop.py:310-411`（执行工具） | 20 min | 工具结果怎么变成 message，什么时候终止 |
| 4 | `base_tool.py` + `tool_schemas.py` | 15 min | 我们要实现的三个方法 |
| 5 | `continuous_token.py:365-395` | 10 min | mask=0 的位置 |
| 6 | `doc_sandbox_fusion.rst` | 10 min | 官方怎么做沙箱（对照我们的 PythonTool） |

## 八、读完要能回答

1. `ToolAgentLoop` 的状态机有哪四个状态？什么时候从 `PROCESSING_TOOLS` 回到 `GENERATING`？
2. 工具返回的内容以什么 role 进 messages？它的 token mask 是多少，为什么？
3. `BaseTool` 的 `create` / `execute` / `release` 分别在什么时机被调用？
4. 如果一次生成里模型给了两个工具调用，verl 怎么处理？`max_parallel_calls` 管什么？
5. 我们的 `run_python` 要包成 `BaseTool`，`create` 和 `release` 里该做什么？

## 九、读完之后的复述与修正（自己答的）

| 题 | 答案 | 判定 |
|---|---|---|
| 四个状态 | pending → generating → processing_tools → terminated；工具处理完回 generating | ✅ |
| 工具结果 | `role: "tool"`，mask=0 | ✅ |
| create/execute/release 时机 | 以为是“传给 agent 前 create、agent 释放后 release” | ❌ 修正见下 |
| 并发 | `asyncio.gather` 并发调用，`max_parallel_calls` 限一轮最多几个 | ✅ |
| PythonTool 方法 | create 建沙箱、execute 跑代码、release 销毁 | ⚠️ 方向对，细节要补 |

### 修正：`create` / `release` 是每次工具调用都走一遍

`tool_agent_loop.py:472-496`：

```python
tool = active_tools[tool_name]                        # 工具实例全局一份
instance_id, _ = await tool.create(create_kwargs=...)  # 每次调用都 create
tool_execution_response, ... = await tool.execute(instance_id, tool_args, agent_data=agent_data)
finally:
    if tool and instance_id:
        await tool.release(instance_id)                # 同一次调用里就 release
```

所以生命周期是「工具实例化一次 → 每次调用 create/execute/release」。
**`release` 不是 rollout 结束，而是每次调用结束**——这决定了有状态工具没法靠 release 收尾。

### 三种终止条件（`tool_agent_loop.py:292-294`）

```python
len(response_mask) >= response_length          # 长度超限
assistant_turns >= max_assistant_turns         # 模型说话次数上限
user_turns >= max_user_turns                   # 工具结果回灌次数上限
```

## 十、今天的决定：沙箱做成**无状态**

“less is more，相信模型的能力”——每次工具调用起一个干净进程，不保留变量。

这个选择带来的三个约束：

1. **system prompt 必须写清楚**“每次调用是独立进程，变量不会保留”，否则模型会写
   `x = 5` 再 `print(x)`，直接 NameError；
2. 工具输出要截断（`max_tool_response_length`，默认我们设 1200 字符），避免一次输出吃掉上下文；
3. 好处是：`create` 只建临时目录、`release` 删目录、`execute` 直接复用 Day 18 已测过的
   `run_python()`，不需要维护常驻 REPL，也不会有跨样本状态泄漏。

## 结论：Day 29 要写的东西

- `src/agentic_rl/tools/python_tool.py`：`PythonTool(BaseTool)`，`create` 建临时目录、
  `execute` 调 `run_python` 并返回 `ToolResponse`、`release` 清理；
- 工具 schema（OpenAI function 格式）：`{"name": "python", "parameters": {"code": "string"}}`；
- 单测：正常执行、超时、报错、输出截断、release 后目录消失；
- 数据侧：`extra_info.tools_kwargs` 带上超时/内存限制。
