# Day 19：ReAct 多轮循环（prompt Agent，baseline 1）

## 今天做了什么

把「模型写代码 → 沙箱执行 → 结果拼回上下文 → 再问模型」串成一个循环，并在本地用小模型
真跑了一遍。

| 文件 | 作用 |
|---|---|
| `src/agentic_rl/agent/parse.py` | 解析工具调用（`<tool_call>` JSON + 代码块兜底）、拼 observation |
| `src/agentic_rl/agent/react.py` | `run_react(question, chat=..., execute=..., max_turns=4)`，返回 `AgentResult`（答案、步骤、轮数、错误） |
| `src/agentic_rl/prompts.py` | 定下 `REACT_SYSTEM_PROMPT`：工具格式、observation 格式、`\boxed{}` 收尾 |
| `scripts/react_local.py` | 本地跑 Qwen2.5-0.5B-Instruct（MPS）：`--limit/--max-turns/--temperature`，打印轨迹、写 jsonl |
| `tests/test_react.py` | 14 个测试：解析 6 个、observation 2 个、循环 6 个（含真沙箱、报错回传、轮数上限） |

```text
82 passed, 1 skipped     # 新增 14 个，skip 还是 macOS 的 RLIMIT_AS
```

本地实跑（Qwen2.5-0.5B-Instruct，MPS bf16，greedy，`--limit 3`）：

```text
react agent: n=3 acc=33.3% tool_calls=0.33 turns=1.33 errors=0 wall=17s
```

3 道题、0.5B、greedy，**这个准确率没有统计意义**，只看轨迹。产物在
`results/react_local/gsm8k_3.jsonl`（不进 Git）。

## 循环的结构

```text
messages = [system(工具说明), user(题目)]
for turn in 1..max_turns:
    output = chat(messages)                    # 注入点 1
    messages.append(assistant(output))
    call = parse_tool_call(output)             # 没有调用 => 结束，抽 \boxed{}
    if call is None: return 答案
    observation = format_observation(execute(call.code))   # 注入点 2（Day 18 沙箱）
    steps.append(Step(thought, code, observation))
    messages.append(user(observation))
return error="max_turns"
```

三个注入点/约定：

| 约定 | 值 | 为什么 |
|---|---|---|
| `max_turns` 的含义 | **模型调用次数**上限；每轮发起调用都会执行，包括最后一轮（它的 observation 不再回传） | 和 rollout 的硬上限对齐，避免「多给一轮」抬高 baseline |
| observation 的角色 | `user` | Qwen 的 chat template 对 `tool` 角色支持依版本而异，`user` + `<observation>` 标签最稳 |
| 轮数用完 | `error="max_turns"`，答案按最后一条输出尽力抽 | baseline 里这批算错；不许额外补一轮 |

## 今天真跑出来的四个结果

### 1. 0.5B 不主动调用工具（原 prompt）

前两道题各 1 轮就结束，没有任何工具调用，直接写 CoT 答案。算术还错了：

```text
Total eggs laid per day = 16 eggs/day × 7 days/week = 112 eggs/week
Remaining = 112 - 9 = 103 eggs/week
Daily earnings = 103 × $2 = $206        # gold = 18
```

题面问的是「每天」，它按一周算，还把早餐和烘焙的量算混了。

### 2. 加 one-shot 示范仍然不调用

把一段「问 → `<tool_call>` → `<observation>` → `\boxed{}`」的示范塞进 system prompt，
0.5B 依然 0/2 调用。所以问题不是「格式没说清楚」，是 0.5B 的指令遵循能力不够——
这正好说明 baseline 1 要在 Day 20 换成 **Qwen3-1.7B** 再测，0.5B 的结论不能外推。

### 3. 它其实会写代码块（3 题正式跑，第 1 题）

第 1 题它输出了一个 ```python 代码块（不是 `<tool_call>` JSON），宽松解析兜底接住了：

```python
# Calculate total earnings from selling eggs
total_eggs_per_day = 16
eggs_baked_per_day = 4
price_per_egg = 2

earnings_per_day = (total_eggs_per_day - eggs_baked_per_day) * price_per_egg
print(f"{earnings_per_day:.2f} dollars")
```

observation 是 `24.00 dollars`，模型照着答 24.00。**代码能跑、格式能被接住，但计划是错的**：
漏了「早餐吃掉 3 个蛋」，所以 `(16-4)*2=24` 而不是 `(16-3-4)*2=18`。

这是今天最重要的一条：**工具执行只放大计划的正确性，不修正错误的计划**。RL 要学的不是
「会不会写 Python」（0.5B 都会），而是「计划对不对、结果要不要验」——而唯一的监督信号还是
最终答案对不对。

### 4. 它能读懂 observation

手动喂「题目 → 助手发起一次正确的工具调用 → 真实 observation（stdout=18）」，
模型直接回答「Janet makes $18 every day」。所以瓶颈在**发起调用**，不在**使用结果**。
这对后面的训练是坏消息也是好消息：坏消息是格式/调用意愿要靠训练补；好消息是
「读结果 → 下结论」这一环不需要额外教。

### 复盘：错误发生在调用工具之前（用户看轨迹后的结论）

模型代码只减了 "baked 的 4 个"，没减 "早餐吃掉的 3 个"，所以**计划在调用工具之前就错了**。

- 工具执行成功、输出 24.00，模型据此回答 24.00：工具把一个错误计划「验算」成了自信的答案；
- 工具只能保证「算得对」，保证不了「算的是对的式子」——漏一个条件，代码照样跑通；
- 如果它心算，错误可能表现为算术失误；有了工具，错误转移到「建模」这一步，反而更隐蔽；
- 所以 RL 要学的是：把题目里每个量都落进式子、算完回头核对（16−3−4=9，9×2=18），
  而不是「会不会写 Python」——0.5B 已经会写。

### `max_turns` 的真实语义（用户抓到的文档错误）

原来写成「4 轮 = 最多 3 次工具 + 1 次回答」，但代码是先执行、再检查轮数：**最后一轮发起的
调用也会执行**，只是它的 observation 不再回传，等于白跑一次。4 轮最多 4 次工具调用。
文档已改。以后接 verl（Day 29）可以决定「最后一轮不执行」省掉这次沙箱开销，
代价是 `num_tool_calls` 的语义要跟着变。

## 格式与解析的三个决定

1. **训练侧格式对齐 Qwen 原生**：`<tool_call>{"name": "python", "arguments": {"code": "..."}}`
   ——verl 的多轮工具调用（Day 29）按这个格式解析，baseline 1 用同一个接口才有可比性。
2. **解析器宽松**：优先 JSON，其次 `<tool_call>` 里套代码块，最后整段里任意 ```python 块。
   0.5B 冒烟就是靠第三条接住的。宽松只帮 baseline，不影响训练侧的格式要求。
3. **答案抽取分两层**：
   - `run_react` 默认 `extract_last_boxed`（严格，对应 prompt 的约定）；
   - 本地脚本按数据集传 `extract_gsm8k_answer`（有「最后一个数字」兜底，和 Day 17 的
     baseline 0 同一套）；
   - Day 20 报数时用 `last_response` 过 Day 16 的 `grade()`，和 CoT baseline 完全一致。

## 设计取舍（面试会被问）

1. **为什么 `chat` 和 `execute` 都注入**：循环不依赖 transformers/vLLM，也不依赖真子进程，
   测试里两行就能造出「模型说错话」「工具报错」的假场景；云端换模型不动循环。
2. **为什么 observation 不用 `tool` 角色**：Qwen2.5 的模板没有 `tool` 分支（Qwen3 有），
   用 `user` + 标签能跨模板；代价是模型可能把 observation 当成「用户插话」，但实验里没出现。
3. **为什么轮数用完直接算错**：训练时 rollout 有硬上限（Day 29 定），baseline 如果允许
   「再补一轮」就相当于多给预算，四组对比不公平。
4. **为什么 greedy 跑本地**：调循环要可复现，采样会让同一条轨迹每次不一样；评测温度
   还是 Day 17 记的待定项，Day 20 看 baseline 0 的实际分布再定。

## 已知缺口

| 缺口 | 影响 | 什么时候处理 |
|---|---|---|
| 一次输出多个 `tool_call` 只执行第一个 | 模型可能写两个块，第二个被忽略 | Day 29 接 verl 时看它的多调用语义 |
| baseline 的宽松解析和训练格式不一致 | 严格说 baseline 用的接口比训练「宽容」 | Day 20 先用 1.7B 看零样本 JSON 合规率；如果 1.7B 稳定，就关掉代码块兜底再报数 |
| prompt 强度没定 | 强制「每步都调工具」会抬高调用率、拉低效率 | Day 20 对比 zero-shot / one-shot 的调用率再定 |
| 上下文没测 | 4 轮 ×（回答 ≤1024 + obs ~60 token）在 0.5B 上没压力 | 1.7B 回答变长后再看，Day 29 定 `max_model_len=4096` |

## 后面的顺序（建议调整）

今天（周日）已经用完周末的整块时间，Day 20 需要开云 GPU，得等下一个周末。中间的工作日
可以先做**本地能做的 Day 21–23**：

1. **Day 21**：读 DeepSeekMath 的 GRPO 部分，手推组内 advantage 和 KL；
2. **Day 22**：读 verl 的 GSM8K GRPO 示例 + 多轮工具调用文档（为 Day 20 装环境做准备）；
3. **Day 23**：数据预处理 + 把判分接成 verl reward 函数（本地单元测试）；
4. 到周末再开 **Day 20**（云环境 + baseline 0/1），然后 Day 24 训练。

这样云上的时间全花在「装环境 + 真跑」，不浪费在工作日晚上。
