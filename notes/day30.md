# Day 30：工具版数据和工具配置

目标：把「题目 → 多轮 rollout 能用的数据 + 工具声明」这条链路搭好，为 Day 31 的冒烟做准备。

## 产出

| 文件 | 内容 |
|---|---|
| `src/agentic_rl/data/tool_datasets.py` | `build_tool_records` / `to_tool_parquet`：CoT 版数据 + 工具 prompt + `tools_kwargs` |
| `scripts/build_tool_data.py` | 生成 `gsm8k_train_tool.parquet` / `math_train_tool.parquet` |
| `configs/tools/python_tool.yaml` | verl 的工具配置（class_name / config / tool_schema） |
| `configs/grpo_tool_qwen3_1_7b.sh` | 带工具的 GRPO 启动脚本（Day 31 冒烟用） |
| `src/agentic_rl/prompts.py` | 工具版 system prompt 加「每次调用独立进程」 |
| 测试 | `tests/test_tool_datasets.py`（6 个）、`tests/test_tool_config.py`（5 个） |

## 三个关键点

### 1. 数据和 CoT 版只差两处

`build_records` 加了两个参数（`system_prompt`、`extra_extra_info`），工具版复用同一套
去重/抽 gold/编号逻辑：

```python
build_records(rows, dataset, system_prompt=REACT_TOOL_SYSTEM_PROMPT,
              extra_extra_info={"need_tools_kwargs": True, "tools_kwargs": {...}})
```

`extra_info.tools_kwargs` 最终会变成 `tool.create(create_kwargs=...)` 的参数
（`tool_agent_loop.py:486`），所以我们把超时/内存/截断从配置传进沙箱。

### 2. 工具配置的 YAML 结构

`verl/tools/tool_registry.py:55-78` 的规则：

```yaml
tools:
  - class_name: "agentic_rl.tools.python_tool.PythonTool"   # 完整模块路径
    config:
      type: native                                          # 只支持 native
      timeout_s: 5.0
    tool_schema:                                            # OpenAI function 格式
      type: function
      function: {name: python, description: ..., parameters: ...}
```

**`class_name` 要能被 import**，所以启动脚本里必须把 `src/` 加进 `PYTHONPATH`——
这是最容易漏的一步（Day 31 冒烟时如果报 `ModuleNotFoundError: agentic_rl`，先查这里）。

### 3. 多轮训练的几个参数

| 参数 | 值 | 理由 |
|---|---|---|
| `multi_turn.enable` | true | 打开多轮 |
| `multi_turn.format` | `hermes` | Qwen3 的工具调用是 `<tool_call>{json}</tool_call>`，对应 hermes 解析器（`qwen3_coder` 是 Coder 专用的 XML 格式，别选错） |
| `multi_turn.tool_config_path` | `configs/tools/python_tool.yaml` | 工具声明 |
| `multi_turn.max_assistant_turns` | 4 | 对应我们 baseline 1 的 `max_turns=4` |
| `multi_turn.max_user_turns` | 4 | 工具结果回灌次数上限 |
| `multi_turn.max_parallel_calls` | 1 | 一次只允许一个工具调用（小模型并行调用容易乱） |
| `multi_turn.max_tool_response_length` | 400 token | 我们截断到 1200 字符 ≈ 300–350 token |
| `agent.default_agent_loop` | `tool_agent` | 从单轮切到多轮 agent loop |
| `data.max_response_length` | 2048 | 工具返回的 token 也算在 response 里，比纯推理的 1024 放宽 |

## 还没验证的（Day 31 冒烟要盯）

1. **vLLM 能不能跑多轮**：官方文档示例用 sglang，v0.9.1 的 agent loop 走 HTTP client，
   vLLM 应该也行，但这是第一个要确认的；不行就装 sglang 换后端。
2. **工具 token 的 mask**：从日志里看 `response_length` 和各轮 observation 的位置，
   确认工具返回段落 mask=0（`continuous_token.py:393`）。
3. **工具调用率**：第一个 checkpoint 之前，先看 `tool_calls` 相关指标是不是非 0。
4. **数据路径**：`gsm8k_train_tool.parquet` 要在云端重新生成（本地只生成了 `/tmp` 里的测试版）。

## 明天（Day 31）

冒烟流程：装 `PYTHONPATH` → 生成工具版 parquet → 跑 2 步冒烟 → **人工看几条 rollout 轨迹**，
确认工具真的被调用、observation 进了上下文、mask 正确 → 没问题再启动正式训练。

## 补充：baseline 1 要重跑（Day 31）

加了「无状态」说明之后，baseline 1（用旧 prompt 跑的 56.0%）和训练侧的 prompt 不一致了，
四组对比的「同一个工具接口」前提被破坏。决定 **Day 31 开机器时重跑 baseline 1 全量**
（`scripts/cloud/baselines.sh` 里的 react 段，约 50 分钟）。

同时发现第二处不一致并已修：**工具 schema 的描述**原本有两份——

- `agent/render.py:PYTHON_TOOL`（baseline 1 用）：「Execute Python code in a sandbox...」
- `configs/tools/python_tool.yaml`（训练用）：「...fresh process...」

同一个工具，两个方法看到的说明不同，同样不可比。现在统一成**一份来源**：

```python
# render.py
from agentic_rl.tools.python_tool import PYTHON_TOOL_SCHEMA as PYTHON_TOOL
```

并加了测试 `test_yaml_schema_matches_python_schema`，比较 YAML 和 Python 两份 schema
（去空白后逐字相等），以后改一份忘另一份会直接挂测试。
