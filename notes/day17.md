# Day 17：评测脚本（vLLM 批量生成 + 判分 + 统计）

## 今天做了什么

把「题目 → prompt → 生成 → 判分 → 统计」串成一条流水线，本地不需要 GPU 就能跑通后半段。

新增/修改：

| 文件 | 作用 |
|---|---|
| `src/agentic_rl/eval/datasets.py` | 读 `.jsonl` / `.parquet`，统一成 `Problem(id, question, gold, dataset)`；GSM8K 的 gold 复用 Day 16 的 `extract_gsm8k_answer` |
| `src/agentic_rl/eval/generate.py` | `build_prompt`（chat template + `enable_thinking=False`）、`generate_batch`（vLLM，`import vllm` 放函数内，返回 `Completion`） |
| `src/agentic_rl/eval/run.py` | `evaluate(problems, generate, prompt_fn=..., out_path=...)`，边跑边写 jsonl |
| `src/agentic_rl/eval/metrics.py` | `Completion`（文本 + `finish_reason`）、`EvalRecord` 加 `id`/`sample_idx`/`dataset`/`finish_reason`、`EvalSummary` 加 `num_truncated`，`save_records` / `load_records` |
| `scripts/eval_zeroshot.py` | CLI：云端真生成，或 `--responses` 读现成回答 |
| `tests/fixtures/*.jsonl` | 6 道 GSM8K + 6 条手工写的回答（对/错/歧义/空/截断） |
| `tests/test_eval.py` | 16 个测试，本地全绿 |

```text
57 passed, 4 skipped     # 4 个 skip 还是 Day 18 的沙箱
```

本地冒烟：

```bash
.venv/bin/python scripts/eval_zeroshot.py \
  --data tests/fixtures/gsm8k_sample.jsonl \
  --responses tests/fixtures/responses_gsm8k.jsonl \
  --out results/eval/smoke_gsm8k.jsonl
# zero-shot CoT (gsm8k): n=6 acc=33.3% tool_calls=0.00 turns=1.00 errors=2 truncated=1
```

这个 33.3% **不是模型能力**：`--responses` 分支没有调用任何模型，回答是从 `tests/fixtures/responses_gsm8k.jsonl` 里查表读出来的。验证方式：整次运行 0.16 秒，`vllm` / `transformers` / `torch` 一个都没被导入。它的作用只是证明判分、统计、落盘这条链路对（对/错/歧义/空/截断五种情况都按预期处理）。

## 流水线

```text
load_problems          .jsonl/.parquet -> Problem(id, question, gold, dataset)
  -> prompt_fn         Problem -> str：chat template，Qwen3 关 thinking
  -> generate          vLLM 批量生成，每题 n 条 -> Completion(text, finish_reason)
  -> grade             Day 16 的判分器，按数据集选抽取器
  -> EvalRecord        一行一条，写 jsonl（含 finish_reason）
  -> summarize         准确率、平均工具调用、平均轮数、错误数、截断数
```

## 今天想清楚的几个问题

### 1. 为什么评测代码里没有模型？

判分和统计是纯 CPU 逻辑，不该依赖 GPU。生成被隔离成一个注入的函数
`generate: list[str] -> list[list[Completion]]`：

- 本地用假生成器（读现成回答）就能测通判分、统计、落盘，一分钱不花；
- Day 19 的 ReAct Agent、Day 25 的多个 checkpoint 评测，都塞进同一个接口；
- 云端换模型、换采样参数只改最外层，评测代码不动。

真正的模型调用在 `scripts/eval_zeroshot.py` 的 `else` 分支：`AutoTokenizer` 加载
Qwen3-1.7B 的 chat template → `vllm.LLM.generate`。vLLM 在 Mac（MPS）上跑不起来，
所以这条分支只在云 GPU 上跑，第一次真跑是 Day 20。

### 2. 为什么把拼 prompt 也做成注入（`prompt_fn`）？

`evaluate` 里只有「判分 + 统计 + 落盘」是不变的，prompt 是变化的那一维：
CoT baseline 用 `COT_SYSTEM_PROMPT`、ReAct 用工具说明、SFT checkpoint 用它自己训练时的
chat template。把变化的部分放在调用方，`evaluate` 一行都不用改。

一开始写的是 `evaluate(problems, prompts, generate)`，传两个平行列表。问题很明显：
`prompts[3]` 配到 `problems[4]` 上不会报错，只会静默判错——靠运行时 `len()` 检查兜底，
是用检查去补一个本可以靠类型避免的坑。改成 `prompt_fn: Problem -> str` 后错位在结构上
就不可能发生，调用方也少写一行。

`prompt_fn` 设成**必填**（不给默认的 `lambda p: p.question`）：真评测忘了传 chat template，
模型看到的是裸题面，准确率会静默崩掉。云端按小时计费，这种坑不能留。

注意 Day 19 的 ReAct 里 prompt 是随轮数增长的对话历史，不是 `Problem -> str` 的纯函数；
那时要换掉的是整个 `generate`（多轮循环），`evaluate` 仍然不用改——注入点选在「生成」
这一层而不是「prompt」这一层，就是为了这个。

### 3. CoT 和 Qwen3 的 thinking 模式是两回事

这是今天最容易混的一点。三个不同层面的东西：

| | 是什么 | 谁提供 | 我们项目里 |
|---|---|---|---|
| **prompt 层面的 CoT** | system prompt 要求「step by step」，推理写在正文里，最后给答案 | 任何模型，靠 prompt | **就是 baseline 0**（`COT_SYSTEM_PROMPT`） |
| **Qwen3 的 thinking 模式** | 回答前先输出 ` thinking...`，是官方用 RLVR 训出来的「长推理档位」，几百到几千 token，会自我检查、反复验算 | Qwen3 自带，chat template 的 `enable_thinking` 控制 | **关掉**（`config.ENABLE_THINKING = False`） |
| **训练层面的长 CoT**（o1/R1 那类） | 用 RL 让模型学会写长推理 | 自己训 | 我们做的是带工具的 GRPO，不是这个 |

所以 **CoT baseline 依然存在**，它靠 prompt 触发，不需要 thinking 模式。非思考模式下
Qwen3-1.7B 照样写完整分步推理，只是不会先输出一段 ` thinking` 块。

关掉 thinking 的五个理由：

1. **归因**。thinking 是官方已经替你做过一遍 RL 的产物。拿它当 baseline，等于用自己的训练
   去比别人的训练成果，差距里混进了「Qwen 官方 RL 的效果」，没法说清是你的方法起了作用。
2. **token 预算**。`MAX_RESPONSE_TOKENS = 1024`，1.7B 的 thinking 很容易写满甚至超过，
   结果答案被截断、`\boxed{}` 没写出来 → 判错，thinking baseline 被系统性低估，数字是假的。
   真要开得把 `max_tokens` 提到 4096+，评测和 rollout 的耗时、显存、预算全要重算。
3. **多轮工具调用会失控**。带工具 GRPO 是 4 轮左右的循环，每轮都 think 一遍，轨迹长度和
   上下文按轮数放大；工具调用的 JSON 还得从 `` 后面解析，thinking 里出现类似格式容易误判。
4. **天花板效应**。1.7B 在 GSM8K 上 thinking 模式本来就明显高于非思考，baseline 越高，
   方法能提升的空间越小，四组对比的差距可能落在噪声里——实验做了但讲不出结论。
5. **训练/评测一致**。`ENABLE_THINKING` 同时管评测和 rollout；两边不一致，评测分布 ≠
   训练分布，GRPO 训出来的模型在评测时掉点，还会被误判成训练有问题。

（顺带纠正一个说法：之前写「和 Qwen2.5 CoT baseline 的可比性」不准确——Qwen2.5-0.5B
只是 Day 19 本地调循环逻辑用的，不是对比组。真正的要求是**我们自己四组之间同一个档位**。）

如果以后想做附加实验：`ENABLE_THINKING=True` + `MAX_RESPONSE_TOKENS=4096`，**四组全开**，
预算按 3–5 倍 token 量重算，结果表里单独注明。优先级低于主线。

### 4. 「模型没写完」和「模型不会做」要分开

见下面取舍 5、6：`Completion.finish_reason` 是唯一可靠的截断信号，`truncated` 和
`error` 两个字段各管一件事。

## 几个设计取舍（面试会被问）

1. **生成函数和拼 prompt 都用参数注入。** 评测逻辑只依赖 `list[str] -> list[list[Completion]]`，
   GPU 依赖只在最外层。（细节见上面问题 1、2。）

2. **评测和 rollout 共用一套采样参数（`config.py`）。**  
   训练时 temperature 0.7，评测时改成 0.0，baseline 之间就不可比了。greedy 评测看着「更稳」，
   但会系统性低估 RL 后的模型（RL 优化的是采样分布）。

3. **`n>1` 一次生成多条。**  
   vLLM 会把同一个 prompt 的 n 条请求一起调度，比循环调用快得多。pass@k 和 Day 26 的
   拒绝采样都靠它。

4. **结果先落盘再统计，明细就是原始数据。**  
   判分器改了（比如发现某个边界判错），可以直接重判 jsonl，不用重新花 GPU 时间生成。
   云端按小时计费，这一条很值钱。

5. **空回答、截断、判分异常都记 `error`，不中断评测。**  
   `accuracy = correct / n` 里空回答算错（它确实没答对），但错误单独计数，
   避免「模型输出乱码」被误当成「模型不会做」。

   | error | 含义 | 该改什么 |
   |---|---|---|
   | `empty_response` | 一个字都没输出 | chat template / 采样参数 |
   | `truncated` | 撞到 `max_tokens` 且没抽出答案 | `MAX_RESPONSE_TOKENS`、输出长度分布 |
   | `TypeError: ...` | 判分器崩了 | 修判分器（记录里保留了原文） |

   为此 `generate` 返回的不再是字符串，而是 `Completion(text, finish_reason, num_tokens)`。
   vLLM 的 `finish_reason == "length"` 是**唯一可靠**的截断信号；靠「文本长度接近上限」去猜
   不可靠——模型可能刚好在 1023 token 正常结束。

6. **截断 ≠ 答错，两者要分开看。**  
   `EvalRecord.truncated` 只看 `finish_reason`，和判分结果独立；`error="truncated"` 只在
   「截断了且没抽出答案」时打。这样「答案写出来了但后面被截断」不会被误算成错误，
   「被截断导致没写完」也不会被误算成不会做。

   顺带发现一个**已知的宽松处**：GSM8K 抽取器兜底「最后一行最后一个数字」，所以截断在
   `\boxed{6` 这种位置时回答仍然会被判对
   （`tests/test_eval.py::test_truncated_mid_boxed_falls_back_to_last_number` 把这个行为钉住了）。
   后果是 accuracy 可能略微高估。分析时要交叉过滤 `finish_reason == "length"` 的记录；
   Day 23 写奖励函数时也要考虑：训练早期大量 rollout 被截断，兜底数字会给出噪声奖励。

7. **明细记录 `id` 和 `sample_idx`。**  
   断点续跑、把生成结果和题目对齐、看某道题的第 2 条采样，都靠这两个字段。

## 数据集选型：MATH-500 vs verl 的 MATH

两个不是「同一份数据的两种格式」，而是**不同规模的评测集**：

| | HuggingFaceH4/MATH-500 | DigitalLearningGmbH/MATH-lighteval（verl 用的） |
|---|---|---|
| 内容 | MATH 测试集里挑出的 **500 题**，覆盖同样的 7 个科目和 5 个难度 | MATH 全集：**train 7500 / test 5000** |
| 来源 | OpenAI PRM800K 筛过的子集，去掉了答案有歧义、题面坏掉的题 | Hendrycks 原版 MATH（lighteval 整理，`lighteval/MATH` 已下架，verl 改用这个镜像） |
| 字段 | `problem` / `solution` / `answer` / `subject` / `level` / `unique_id` | `problem` / `solution` / `answer`（verl 的预处理脚本不用 `answer`，而是从 `solution` 里抠最后一个 `\boxed{}` 当 ground truth） |
| 用途 | **报数**：文献里写 “MATH-500” 基本都是它，数字可比 | **训练**：verl 的 `math_dataset.py` 产出 train/test parquet，`reward_model.ground_truth` 就是 boxed 里的答案 |
| 评测成本 | 500 条生成 | 5000 条，10 倍 |

**决定：两个都下，用途分开。**

- **评测用 MATH-500**：500 条、数字能和别人比、便宜 10 倍。全量 5000 条多花的钱只换来更小
  的方差，不值。
- **训练用 GSM8K train + MATH-lighteval 的 train split**（Day 23 的数据预处理）：这就是 verl
  官方示例的路线，`math_dataset.py` 直接产 parquet，省得自己写转换。
- 我们的 `load_problems` 两种都能读（jsonl / parquet，`problem` 或 `question` 字段都认），
  但要注意 **verl 的 parquet 是训练格式**（`prompt` / `reward_model` / `extra_info`），
  评测时得用原始 jsonl 或自己抽字段；字段对不上会报 `KeyError`，Day 20 下完数据先跑
  `--limit 5` 验证。

一个要抽查的点：MATH 的答案里有 `\frac{3}{2}`、`(-\infty, 0)`、`\text{cm}^2` 这类，
Day 16 的 `_safe_parse` 白名单可能解析不了，会退化成字符串比较。Day 20 第一次跑 MATH-500
时人工看 20 条判错的，确认不是判分器的问题。

## 还没定的事

| 待定 | 选项 | 什么时候定 |
|---|---|---|
| 评测采样温度 | 主表 0.7 单条（和训练分布一致）/ greedy 0.0（和论文常见做法一致）/ 0.7 + n=4 平均 | Day 20 跑完 baseline 0 后 |
| 截断时是否禁用「兜底最后数字」 | 保留（宽松、可能高估）/ 截断时不兜底（严格，但训练早期奖励更稀疏） | Day 23 写奖励函数时，先看真实截断比例 |
| thinking 模式附加实验 | 开 vs 关，四组全开，预算 ×3–5 | 1 月有余力再说 |

## 云上怎么跑（Day 20 用）

评测 1.7B 不需要 2 卡，单卡 4090 48G 就够，但注意 AGENTS.md 的规矩：开机前写好命令，跑完关机。

```bash
export HF_ENDPOINT=https://hf-mirror.com PYTHONUNBUFFERED=1
# 数据在数据盘：/data/datasets/gsm8k/test.jsonl、/data/datasets/math500/test.jsonl
python scripts/eval_zeroshot.py \
  --data /data/datasets/gsm8k/test.jsonl --dataset gsm8k \
  --model /data/models/Qwen3-1.7B \
  --out /data/results/gsm8k_zeroshot.jsonl 2>&1 | tee /data/logs/eval_gsm8k.log
```

MATH-500 加 `--dataset math`。两个数据集共用一次 vLLM 加载会更省时间（`generate_batch`
支持传 `llm=`），但脚本先按最简单的写法来，等 Day 20 看实际耗时再优化。

## 明天

Day 18：Python 沙箱——子进程、超时杀进程组、`resource.setrlimit` 限制内存、输出截断。
重点是想清楚「为什么不能直接 `exec()` 模型生成的代码」。
