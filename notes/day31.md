# Day 31（工作日准备 + 附加学习）：mask、loss 聚合与上云脚本

Day 31 本身要上云（冒烟 + 重跑 baseline 1），是周末的活。今天这 1 小时只做三件事：
读 mask 的代码路径、review 两个新脚本、过一遍周末清单。**不动机器**。

## 1. 要能脱稿讲清楚的代码路径（约 20 分钟）

`AgentLoopOutput.response_mask` 的约定（`multiturn/agent_loop.py:95`）：
**1 = 模型生成的 token，0 = 工具返回 / 模板补的 token**。actor loss 用它做加权。

它不是最后单独算出来的，而是**拼接时就标好**的，两个 merge 各管一段：

| 时机 | 调用 | 代码 | mask |
|---|---|---|---|
| 模型生成完一轮 | `ct_merge_assistant_token` | `tool_agent_loop.py:274-282` | `kind == "assistant"` → `[1] * appended` |
| 工具返回写回上下文 | `ct_merge_context_msg` | `tool_agent_loop.py:386-397` | `kind == "context"` → `[0] * appended` |
| 两次 merge 之间补的模板 token | `align_response_metadata` | `continuous_token.py:397-414` | boundary token → 0 |

rollout 结束时 `prompt_ids` 是「prompt + 全部轮次」拼好的完整序列，`response_ids`
只是最后 `len(response_mask)` 个（`tool_agent_loop.py:183-197`）。

**三个自测问题**（答不上来就回去看代码）：

1. 工具返回的 token mask=0，那它还有梯度吗？还在上下文里吗？
   → 它自己的「预测项」没有梯度（loss 里乘 0），但仍**在 attention 上下文里**：
     后面 token 的梯度会穿过它传回来。准确说法见下面「讨论后的准确说法」。
2. 模板补的 `<|im_start|>tool` 这类 boundary token 为什么也不能是 1？
   → 不是模型生成的；算 loss 等于训练模型去预测模板。
3. 如果 mask 全错了（工具 token 全是 1），训练会怎样？
   → 模型被训练去「续写工具输出」，reward 仍然只看最终答案，所以短期指标可能正常，
   但策略会学歪，且 advantage 被大量非决策 token 稀释。这就是冒烟必须先看 mask 的原因。

### 讨论后的准确说法（2026-11-11）

**mask 不是「反向时把梯度掩掉」，是 loss 里乘 0。** per-token loss 对所有位置都算，
再按 mask 聚合：

```python
pg_loss = agg_loss(loss_mat=pg_losses, loss_mask=response_mask, loss_agg_mode="token-mean")
# token-mean: masked_sum(loss_mat, loss_mask) / loss_mask.sum()
```

见 `third_party/verl-read/verl_trainer_ppo_core_algos.py:1140-1173`（`agg_loss`）和 `:1280`。
mask=0 的位置没有 loss 项，autograd 自然给 0 梯度，不需要动 backward。

但**不能理解成「把这些位置从计算图里摘掉」**：它们仍在 causal attention 的上下文里，
后面 token 的梯度会穿过它们的 K/V 传回参数。准确说法是：掩掉的是「预测这些 token」这一项，
不是它们的全部梯度。也不能摘——摘了第二轮 assistant 就看不到 observation 了。

**为什么全标 1 有害**（不要用「参数多、更新慢」解释，那也是「为什么 2 步看不出来」）：

1. **目标错了，不只是噪声**：`log π_θ(tool_token)` 不是策略似然（这些 token 不是从 `π_old`
   采样的），当动作会把策略梯度估计变成「对工具输出做行为克隆」，优化的是另一个目标，有偏；
2. **聚合被稀释**：token-mean 的分母是 `loss_mask.sum()`，工具 token 算进去会摊薄真正决策 token
   的有效学习率；占比不小（假轨迹里 132/612 ≈ 22%）；
3. **表现**：模型可能学会自己编 `<tool_response>`，或跳过调用直接给答案；reward 只看最终答案，
   这两种都不会报警。短期不明显的具体原因：第一步 `old_log_prob` 用当前参数重算，ratio≈1，
   所以不会立刻爆，只是每步往错误方向推一点，300 步才显形。

**面试口径**：mask 标的是「哪些 token 是策略的动作」；工具返回是环境给的 observation，
在 loss 里权重为 0，但保留在上下文里供后续 token 做 attention。把它算进 loss 会引入一个
不属于 RL 目标的行为克隆项，还会稀释 token-mean 的梯度。

动手验证：`learn/day31_mask/toy_mask_grad.py`（4 个 token、mask=[1,0,1,1]，对比
`logits.grad[1] == 0` 但 `embedding.grad[1] > 0`）。

## 1.5 今天实际跑出来的（2026-11-11）

```text
logits 梯度范数（按位置）
  mask 全 1 : [0.354, 0.354, 0.345, 0.011]
  mask=0@1  : [0.106, 0.000, 0.461, 0.001]
embedding 梯度范数（按位置）
  mask 全 1 : [8.610, 6.439, 3.191, 0.138, 0, 0]
  mask=0@1  : [0.895, 0.001, 3.349, 0.005, 0, 0]
```

- 位置 1 的 `logits.grad` 从 0.354 变成**恰好 0**：它自己的预测项被排除了；
- 位置 1 的 `embedding.grad` 从 6.44 掉到 0.001，但**不为 0**：后面的 token 还能看到它，
  梯度只是被 attention 权重摊薄了；
- 把 `MASK` 改成全 1 再跑，就能看到「工具 token 进了 loss」时长什么样。

## 2. 今天新加的东西

| 文件 | 作用 |
|---|---|
| `src/agentic_rl/tools/mask_report.py` | 按 mask 连续段切 token、解出文本、判「mask 坏了」的三条性质 |
| `src/agentic_rl/tools/debug_agent_loop.py` | 子类化 `ToolAgentLoop`，注册成 `tool_agent_debug`，只读 `AgentLoopOutput` 打日志 |
| `configs/tools/agent_loop_debug.yaml` | 上面的注册文件（`agent_loop_config_path` 读 list + `_target_`） |
| `scripts/inspect_tool_rollout.py` | 读 `trainer.rollout_data_dir` 的 dump，汇总工具调用率 / 轮数 / acc，打印完整轨迹 |
| `configs/grpo_tool_qwen3_1_7b.sh` | 加 `MASK_DEBUG=1`（换 debug loop）和 `DUMP_DIR`（dump 轨迹）两个开关 |
| `scripts/check_prompt_budget.py` | 用 tokenizer 量工具版 prompt / observation 的 token，防 `filter_overlong_prompts` 静默丢样本 |
| `scripts/plot_training.py` | 自动识别带工具日志，改画 `agent_loop/tool_calls`（注意是**耗时秒数**，不是调用次数） |
| `learn/day31_reward/format_bonus_demo.py` | 0.1 格式分在 GRPO 里的作用（组内有差异才会影响 advantage），Day 34 消融时用 |

### 本地量到的 token 预算（Qwen3 tokenizer，全量）

| 数据 | 样本 | p50 | p95 | max | 结论 |
|---|---|---|---|---|---|
| GSM8K train | 7473 | 357 | 402 | 513 | 768 够 |
| MATH train | 7436 | 350 | 515 | **888** | **17 条超 768，会被丢掉** → 预算改 1024 |

observation（`max_tool_response_length=400`）：标量输出 34 token、报错 54、20 行输出 268，
都在 400 以内。所以配置里 `data.max_prompt_length` 从 768 改成了 **1024**。

冒烟日志里期望看到：

```text
[mask-debug] sample 1: turns=2 tool_calls=1 response=612 tok (mask=1: 480, mask=0: 132, segments=3)
  mask=1 n=352 | <|im_start|>assistant ...
  mask=0 n=132 | <|im_start|>tool <tool_response> ...
  mask=1 n=128 | ...
  ok: 工具观察段 mask=0
```

出现 `!!! 调用了 N 次工具，但 mask 全为 1` 就停下，别开正式训练。

## 3. 上云 checklist（约 2 小时，2×4090）

已封成三个脚本，别手敲长命令：

| 步骤 | 命令（本地/云上） |
|---|---|
| 同步代码 | 本地 `bash scripts/cloud/sync.sh zhixing-2x4090` |
| 装环境（幂等） | 云上 `bash scripts/cloud/setup.sh` |
| 冒烟 + 查 mask + 打轨迹 | 云上 `bash scripts/cloud/day31.sh` |
| baseline 1 全量 | 云上 `bash scripts/cloud/baseline1.sh` |

要一次跑到底（冒烟 → baseline 1 → 300 步训练 → 自动评测）：`bash scripts/cloud/day31_session.sh`。
盘保留时 `setup.sh` 会先试 `import torch, vllm, verl`，能过就跳过安装。

```text
0:00  开机，nvidia-smi + 内存，确认数据盘还在
0:05  本地 bash scripts/cloud/sync.sh zhixing-2x4090
0:10  云上 bash scripts/cloud/setup.sh（新盘 30–40 分钟，旧盘 1–2 分钟）
0:35  bash scripts/cloud/day31.sh
      脚本自己会：生成工具 parquet → 2 步冒烟 → 查 [mask-debug] → 打 2 条轨迹
      人工再看一遍 /root/results/tool_smoke_traces.txt：observation 有没有被第二轮用上
0:50  bash scripts/cloud/baseline1.sh（tmux，约 50 分钟；--max-turns 4 对齐训练）
1:40  两件事都通过 → 正式训练：
      STEPS=300 NGPU=2 TP=2 ROLLOUT_GPU_MEM=0.4 bash configs/grpo_tool_qwen3_1_7b.sh  # tmux，约 11h
      没通过 → 先记下失败点，今天不烧正式训练
2:00  拉 /root/results/*.jsonl 回本地，写 notes，勾 PLAN
```

可能的坑，按概率排：

1. `ModuleNotFoundError: agentic_rl` → `PYTHONPATH` 没带 `src/`（脚本里已 export，检查是否被覆盖）；
2. vLLM 后端多轮不通 → 换 sglang 后端，其余参数不动；
3. 工具一次都没被调用 → 先看 parquet 里 `extra_info.tools_kwargs` 和 system prompt 是不是工具版；
4. `max_response_length=2048` 不够（工具输出 + 4 轮）→ 先看 `response_length/clip_ratio`，再决定加到 3072。

## 4. 本地验证

`.venv/bin/python -m pytest`：154 passed，1 skipped（`test_sandbox.py` 的内存上限在 macOS
上 `setrlimit` 直接 EINVAL，只在 Linux 生效）。

查看器用假 dump 跑过一遍（`/tmp/demo_dumps`），汇总和轨迹打印都正常。

## 5. 附加学习：loss 聚合与长度偏差（不上机器的这天）

> 1 小时版：只做 5.1，做完就收工；5.2（ReTool）留到训练跑起来、等结果的时候读。

### 60 分钟安排（只做 5.1）

| 时间 | 做什么 | 产出 |
|---|---|---|
| 5 min | `python learn/day31_loss_agg/loss_agg_demo.py` | 记住 4 种 mode 的系数差异 |
| 20 min | 读 `agg_loss`（`verl_trainer_ppo_core_algos.py:1140-1210`）和 `:1280` 的调用 | 能写出 token-mean 的公式 |
| 15 min | 自己推：`1/L_i` 为什么纵容「又长又错」；工具 token 算不算进分母 | 两段推导 |
| 15 min | 回答下面 3 问，写进本节 | 3 行答案 |
| 5 min | 合上笔记，用 3 句话讲给「面试官」听 | 口头版 |

### 5.1 四种聚合，差别只有「每个 token 的系数里有没有 1/L_i」

`learn/day31_loss_agg/loss_agg_demo.py`（两条轨迹：100 token / +1 与 400 token / −1）：

| mode | 每 token 系数 | 短轨迹总贡献 | 长轨迹总贡献 |
|---|---|---|---|
| `token-mean`（verl 默认，我们用的） | 1/N | 0.20 | 0.80 |
| `seq-mean-token-mean`（GRPO 原式） | 1/(B·L_i) | 0.50（每 token 系数 0.005） | 0.50（每 token 系数 0.00125，是短的 1/4） |
| `seq-mean-token-sum` | 1/B | 50 | 200 |
| `seq-mean-token-sum-norm`（Dr. GRPO） | 1/(B·L_max) | 0.125 | 0.50 |

Dr. GRPO（*Understanding R1-Zero-Like Training*）指出的两个偏差：

1. **难度偏差**：按组内 std 归一化 advantage，会让简单题/难题的权重失衡；
   → `algorithm.norm_adv_by_std_in_grpo=false`（我们目前还是 `true`）。
2. **长度偏差**：loss 除以各自的 `L_i`，偏向「短的正确答案 + 长的错误答案」；
   → 改成固定长度归一（`seq-mean-token-sum-norm`）。

**我们暂时不改**：baseline 2（纯推理 GRPO）用的是 `token-mean` + `norm_by_std=true`，
四组对比必须同口径；要改就作为单独消融，四组一起重跑。

三个自测问题：

1. `token-mean` 下长轨迹为什么权重更大？如果工具 token 没 mask，会更严重吗？
   （会：分母变大，且工具 token 也参与「话语权」）
2. GRPO 原式的 `1/L_i` 为什么会纵容「又长又错」的回答？
3. 如果带工具训练后 `response_length` 一路涨、acc 不涨，先怀疑什么？

### 5.1.1 自测答案（2026-11-13，按讨论修正）

1. `token-mean` 分母是 batch 内 mask=1 的 token 数，长轨迹有效 token 多 → 份额大。
   工具 token 没 mask 会更严重，而且是**性质变化**：分母变大，同时权重被分给非动作 token，
   等于混进一个「预测工具输出」的行为克隆项。
2. 不是「改进慢」，是**总惩罚不随长度增加**：10 token 的错和 1000 token 的错都拿 `−|A|`；
   每 token 强度被 `1/L_i` 摊薄，长度没有约束。反过来短的正确回答每 token 拿 `+|A|/L`，
   被放大 → 偏向「短对 + 长错」。
3. **advantage 和长度无关**（只看 reward）。长度只能通过两条路起作用：长度与正确率相关
   （长轨迹更容易对 → 额外 token 吃正梯度），或者 `1/L_i` 归一化。
   排查顺序：拆 assistant / observation 长度 → 按 acc 分组看谁变长 → 看 `tool_calls`
   → 看 `format` → 看 entropy/KL。

### 5.1.2 序列级 advantage 和「广播到每个 token」分别干什么

- 是同一个量的两种形状：`[bs]` → `[bs, T]`，**广播不产生新信息**。
- 序列级标量：组内比较、决定整条轨迹被增强/抑制、日志与筛选（全零组无梯度）；本身不产生梯度。
- 广播后：与 `ratio`、`mask` 逐元素相乘进入 loss。一条轨迹内所有动作 token **同向同幅**
  （A 相同），但 `ratio_t` 和 clip 逐 token 不同；工具 token 即使广播到了也被 `mask=0`。
- 一句话：序列级是「评分」，广播是「把同一份评分发给每个 token 的工资单」；
  乘上 mask / ratio / 归一化系数后，每个 token 实际到手的梯度不同。

### 5.2 读 ReTool（arXiv 2504.11536, ICLR 2026），对着我们的设计回答

事实先记牢：Qwen2.5-32B-Instruct，**cold-start SFT（合成带代码的推理轨迹）+ 工具增强 RL
（PPO，只用 outcome reward）**；AIME2024 **67.0%，400 步**，文本 RL baseline 40.0%/1080 步；
cold-start 模型单独就有 40.9%，和文本 RL 持平。分析部分讲了 CI 行为随训练怎么变、
自我纠错怎么出现、代码用途前后差异。

对照问题（写 5 行答案进笔记）：

1. 它为什么一定要 cold-start SFT？我们省掉 SFT 的前提是什么、风险是什么？
2. 它的 reward 只用 outcome，工具调用本身有没有奖励？为什么？
3. 它的「自我纠错」是训练出来的还是 prompt 出来的？在我们的日志里该看哪个指标？
4. 它的 baseline 有哪些？换成我们的四组（CoT / prompt Agent / SFT / 纯推理 RL / 工具 RL）该怎么讲？

**已知风险（写进项目记录）**：Day 19 的 0.5B 实测一次都不主动发 JSON 工具调用；如果
Qwen3-1.7B 在冒烟里 `tool_calls=0`，GRPO 会拿到全同 reward、没有梯度。退路按代价排序：
(a) system prompt 里加 1–2 个 few-shot 调用示例；(b) 提高格式奖励/加「调用一次」小奖励
（Day 34 消融本来就要做）；(c) 少量 cold-start SFT（ReTool 路线，最贵）。

### 5.2.1 ReTool 精读（2026-11-13，老师讲解 + 自己复述后修正）

原文：arXiv 2504.11536，节号更正 —— 分析在 **§3.3 Cognitive Analysis**，§4 是相关工作。

#### §2 方法：两阶段，各买一样东西

- **cold-start SFT 买「协议」**。数据来源：Open-Thoughts 等 → 双校验（人类专家 + R1 打分）
  得到纯文本推理集 `D_init` → 用结构化模板（Figure 8）把**手工计算步骤替换成代码 + 真实执行
  结果** → 格式校验（统一语法，让 RL 阶段能可靠触发 `<code>`）+ 答案校验（答案不一致的整条丢弃）
  → 得到 `D_CI`，拿它 SFT。
- **RL 买「策略」**：PPO（不是 GRPO）、lr 1e-6、max seq 16384、mini-batch 512、**KL=0**、verl。
- **reward 只有 outcome，且是 ±1**：`+1 if is_equivalent(a, â) else -1`；答案必须写在 `\boxed{}`，
  没有单独的格式分。原文明确写了**不给 code executability 奖励**，理由是缓解 reward hacking、
  鼓励多样化解法。（±1 和我们的 0/1 在组内标准化后等价，对仿射变换不变。）
- **rollout**：`<code></code>` 标代码边界，检测到 `</code>` 就暂停生成 → 沙箱执行 → 结果（**成功和
  报错都返回**）注入 `<interpreter></interpreter>` → 继续生成；轨迹是 `t1⊕c1⊕f1⊕…⊕o`。
- **三个工程细节**（都能直接对应我们的实现）：
  1. `interpreter` 段的 token **不进 loss** —— 和我们 Day 31 的 `mask=0` 同结论；
  2. **KV-Cache Reuse**：执行前缓存已有 KV，注入反馈后只对 feedback 段做 prefill
     （对应我们 Day 24 用 dynamic batching 解 ref logprob 317s 那类吞吐问题）；
  3. **异步沙箱池**：pod 当 worker 按空闲度拉任务。我们的 `PythonTool` 只有 `asyncio.to_thread`、
     没有池化；若 Day 32 发现 `agent_loop/tool_calls` 耗时占比高，这是第一个优化点。

#### §3.3 分析方法与六条曲线（Day 32 的模板）

方法：**用训练中每个 checkpoint 在 AIME2024/2025 上跑评测**统计行为指标，不看训练 reward。

| 指标 | 趋势 | 我们的对应指标 |
|---|---|---|
| response length | 先急降后缓升，最终 10k → 6k（−40%） | `response_length/mean` |
| code ratio | 一路上涨，最终 **~98%** | 工具调用率 |
| code lines | 持续涨，最终约 **5 倍** | 每次调用代码行数 |
| correct code counts | 1k → 5k | 正确回答里的调用总数 |
| code pass rate | 正确回答 **≈100% 且稳**；错误回答**下降** | 执行成功率（`exit_code=0`） |
| code invocation timing（首次调用位置/总长） | **前移** | 首次 `<tool_call>` 位置/总长（待加） |

- 长度下降的解释：把手工计算换成代码，token 效率提高；后期回升是代码行为变复杂。
  → 我们若出现「长度降、acc 升」是最好的形态；「长度涨、acc 不涨」按 5.1 的自测 3 排查。
- pass rate 在错误回答里下降 → 代码可执行性与答对强相关，这是它「不需要可执行性奖励」的**相关性证据**
  （不是因果，没做消融 —— 我们 Day 34 补）。
- timing 前移 = 「学会何时用工具」最直接的证据。
- **"Aha moment"（代码自我纠错）**：Figure 4 例子，没 `import numpy` → 报错 → 自己说
  "Oops, forgot to import numpy" → 修正后跑通。训练数据里没有纠错样本。
  ⚠️ 说法要降温：这是**工具反馈介导的实用纠错**，不是通用自我反思；前提是报错回灌 + feedback 不进 loss。
  待查：Figure 7 的 rollout 模板是图片，正文没给文字，需确认里面有没有「报错就修正」的指令
  —— 没有才是纯涌现。
- **code purpose**：用 Doubao-1.5-pro 给代码打标签（计算/验证/枚举…），RL 后用途更多样。
  我们 1.7B 不做自动分类，Day 36 人工标 30 条失败模式即可。

#### 四个内部对照（别说成三个）

| 组 | AIME2024 | 说明 |
|---|---|---|
| Qwen2.5-32B-Instruct | 26.7 | base（是 **Instruct**，不是 base 权重） |
| + Cold-start SFT | 40.9 | 带工具轨迹的 SFT，只这一行就 +14 |
| Text-based RL | 40.0 | **无工具的 RL**，1080 步 = 我们的 baseline 2 |
| ReTool | **67.0** | cold start + 工具 RL，400 步 |

两个观察：**冷启动 40.9 ≈ 纯文本 RL 40.0** —— 「见过带代码的轨迹」几乎等价于「自己用文本 RL 摸索」，
工具 RL 的额外 +26 才是真增量；**67 分里有 14 分是 SFT 的**，这是这篇最容易被追问的归因缺口。

#### 四个对照问题的定稿答案

1. **为什么要 cold start / 我们凭什么省**：PPO 从 32B-Instruct 探索出合法 `<code>` 触发词的
   概率太低，稀疏 outcome reward 下梯度≈0（base 26.7）；一条 SFT 就到 40.9，等于把「协议」的探索
   成本外包给数据，而且顺带灌了「用代码算」的行为模式。
   我们省掉的前提是 **chat template 的 `tools=` 已经把协议免费给到**（Day 20 实测 tool_calls=1.05），
   1.7B 真正要学的是 JSON 合法率、代码可执行率、以及**什么时候该停**（我们靠 `max_assistant_turns=4`
   硬截，轮数用完算错 —— 这是省 cold start 的隐藏代价）。
   ⚠️ 别说成「冒烟 tool_calls 一定不为 0」，改成「前提是…，明天冒烟做最终确认；为 0 就走 few-shot 退路」。
2. **工具调用给不给奖励**：不给。原文说不加可执行性奖励以避免 reward hacking、鼓励多样化；
   证据是 pass rate 曲线（相关性，不是消融）。面试口径：「它的证据是相关性 + 设计取舍，严格因果要靠
   消融，这正是我们 Day 34 补的那组。」→ 我们 Day 29 的「工具奖励恒为 0」有文献依据，Day 34 是反证。
3. **自我纠错是训的还是 prompt 的**：训出来的（训练数据里没有纠错样本），但机制上依赖
   **报错回灌 + feedback 不进 loss**。我们看 `error_then_recover`（同轨迹内失败调用后跟一次成功调用）
   和执行成功率随 step 的变化，**不看 acc**。
4. **baseline 与我们的五段叙事**：它的内部对照见上表，外部有 Qwen2.5-Math-72B(-TIR) 40.0、s1-32B 56.7、
   o1-preview 44.6、QwQ-32B-Preview 50.0、R1-Zero-Qwen-32B 47.0。
   我们的五段：base 78.2 → **prompt 工具 −22**（排除「工具本身有用」）→ SFT +1.1（排除「模仿单轮 CoT 就够」）
   → 纯推理 RL +5.0（排除「会推理就会用工具」）→ 工具 RL（主方法）。
   它证明工具 RL ≫ 纯文本 RL；我们多证一步：**工具 RL ≫ prompt 工具**（它没有 prompt-Agent 这个 baseline）。
   ⚠️ 我们的 SFT 是**单轮 CoT 的拒绝采样 RFT，不是 cold-start 工具 SFT**，不能拿它当「我们也试过冷启动」的证据。

#### 四句话版本（背这个）

1. ReTool 用 cold-start SFT 买协议、用 outcome-only 的工具 RL 买策略，PPO、KL=0、verl。
2. 它的因果缺口是 cold-start 和 RL 没拆干净、也没做「可执行性奖励」的消融 —— 我们各补一半。
3. 分析章节的方法论（拿 checkpoint 跑评测、看行为曲线而非训练 reward）是 Day 32 的模板。
4. 它讲不出「prompt 工具比不用工具还差」，因为它的 baseline 里没有 prompt Agent —— 我们的差异化。

#### 明日冒烟要顺带回答的三个数

1. 长度降了是「效率提升」还是「提前放弃」？（看 acc 与 `error_then_recover`）
2. 执行成功率在涨但 acc 不涨，问题在哪？（看首次调用位置 + 是否在无关步骤调用）
3. 我们 `kl_coef=0.01` vs 它 `KL=0`：是规模、任务难度，还是 PPO/GRPO 差异？（先记录熵曲线再讨论）

### 5.2.2 明日冒烟三题的定稿（2026-11-13，按讨论修正）

#### 题 1：长度变短是效率还是提前放弃 —— 必须按 acc 分层

原答案「变短 + acc 不降 = 好事，变短 + acc 掉 = 提前放弃」方向对，但不够用：

- **acc 的 1–2 点在这个预算下是噪声**（Day 25：200 题子集说 step150 最好、全量说 step400 最好），
  「acc 不变」要写成「在噪声范围内不变」。
- **只看总 mean 会掩盖真相**，三组数一起看：

| 现象 | 效率提升 | 提前放弃 |
|---|---|---|
| 答**对**组长度 | 明显下降 | 不变或也降 |
| 答**错**组长度 | 不变或略升 | 明显下降 |
| 调用次数 / assistant 轮数 | 不变或略升 | **下降** |
| 首次调用位置 | 稳定或前移 | **消失/后移**（干脆不调） |
| `\boxed{}` 命中率（格式分） | 不变 | **下降**（答非所问） |

**总长度下降本身没有方向，只有「错答组不跟着变短」才说明是效率。** ReTool 的 pass-rate 曲线做的是同一件事
——把指标拆成答对组/答错组两条线，一条总曲线什么都能解释。

先手检查：`response_length/clip_ratio` 高不是「变短」而是「不够长」，两者别混。

#### 题 2：「执行成功率涨、acc 不涨」—— 主实验里工具奖励恒为 0

⚠️ **前提纠正**：主实验 `tools/python_tool.py` 的工具奖励**恒为 0**（Day 29 定的，Day 34 消融才引入）。
所以这个背离**不可能**是「给执行成功加奖励」造成的；那套机制属于 Day 34 的对照组。

outcome-only 下出现背离，诊断顺序：

1. **按 acc 分层看成功率**（最重要）：
   - 只涨在答**对**组 → **伴随效应**，正常：答对轨迹本来就更爱写代码，成功率是搭便车。
   - 只涨在答**错**组 → 危险：算力花在「跑得通但没用」的代码上。这不是 reward hacking（没有奖励），
     是**探索偏好漂移**（写代码是低熵高概率行为，KL 约束不住时会朝那边滑）。
2. **看代码内容**：只做 verification 不做 calculation（手算完拿代码验一遍）、或算的不是题目要的量
   → 代码可执行但结论没用上。ReTool 的 code purpose 分析就是为这个准备的。
3. **看首次调用位置**：位置后移到推理末尾 = 代码只是收尾装饰，observation 没回到推理里。
4. **排除口径问题**：训练 T=1.0 采样、评测 greedy（Day 24：训练 reward 走平、评测涨 4 点），
   两者不是同一分布。

长期看，outcome-only 下成功率**不该独立于 acc 持续上涨**；真涨了说明有难度分层（简单题不调也答对，
成功率分母被「没必要调也调」稀释）→ 那就只看**答错组内**的成功率。

#### 题 3：KL —— 它管什么、它为什么能取 0、我们为什么离不开 0.01

我们的配置：`use_kl_loss=true`、`kl_loss_type=low_var_kl`（Day 21 的 k3，恒非负、方差小）、
`kl_loss_coef=0.01`、`entropy_coeff=0.0`。它进 **loss**（不是 reward），形状是按 `response_mask`
平均的逐 token 对数比，再乘系数。唯一作用是**锚**：不许策略离 ref 太远。
KL 是相对**自己的** ref，跨实验比绝对值没有意义，只能纵向看自己的曲线。

ReTool 敢用 0 的三个理由（按重要性）：

1. **PPO 有 critic**：value function 吸收了大部分回报方差，advantage 噪声小。
   我们 **GRPO 没有 critic**，只有组内 mean/std，且开了 `norm_adv_by_std_in_grpo=true`
   把 advantage 尺度强行归一化 → 小 batch 下噪声被放大。这是根因，排第一。
2. **cold-start 初始化 + 只跑 400 步**：起点已在「会写代码推理」的分布上，lr 1e-6 走不远，
   PPO clip 本身也限单步幅度。
3. **任务组内有区分度**：AIME base 26.7%，一组 8 条对错混杂，advantage 信息量大。
   我们 GSM8K base 78.2%，多数组**全对或全错 → std=0 → 无梯度**，只有边界题产生梯度，噪声占比高。

我们的实测证据（Day 25）：`kl_coef=0.001` 跑 400 步，熵 0.165 → 0.045（掉到 1/4）、
KL 0.0009 → 0.058（涨 64 倍）；续跑改 0.01，熵从 0.031 回升到 0.045 并稳在 0.039，
同时 GSM8K 82.5 → 83.2、MATH 62.2 → 62.6。**0.01 是两轮实验调出来的，不是抄的。**

操作规则：

- **别照抄系数，看曲线**。前 30–50 步看 `actor/entropy`、`actor/kl_loss`、`actor/pg_clipfrac`。
- 熵在前 100 步掉超过一半 → 加 KL 或降 lr / 降采样温度；`pg_clipfrac` > 0.2 → 先降 lr 再谈 KL；
  KL 在涨而熵不塌 → 系数已够，别再加。
- 2 步冒烟里熵/KL 没意义，只检查「指标有没有打出来」。
- 细节：KL 是 token-mean，**序列越长总惩罚越大**。我们 2048 的 response 和它 16384 的长 CoT，
  同一系数下实际约束强度完全不同 —— 它 6k–10k 的回答能用 0，我们不能。

#### 三题小结

| 题 | 我的原答案 | 问题 | 正确姿势 |
|---|---|---|---|
| 1 | 变短+acc 不降=好，变短+acc 掉=放弃 | 缺分层，acc 噪声 | 按对/错组拆长度 + 调用次数 + 首次调用位置 + 格式分 |
| 2 | 加了执行成功奖励导致会调不会答 | **前提错**：主实验工具奖励恒为 0 | 按 acc 分层看成功率 + 代码内容 + 首次调用位置 + 排除口径 |
| 3 | KL 差异不懂 | 概念没建立 | critic 有无（根因）+ 初始化与步数 + 任务区分度；别抄系数看曲线 |

## 6. 上机记录：2×5090（2026-11-14 夜 → 11-15 凌晨）

机器：智星云 2×RTX 5090 32GB、驱动 595.84（CUDA 13.2）、16 vCPU、**31GB 内存**、196GB 根盘
（**没有独立数据盘**）。SSH 别名 `zhixing-2x5090`（180.127.11.177:27812）。

### 结论先说

**冒烟没跑通，正式训练没启动。** 卡在内存：31GB 装不下 actor + ref + vLLM 三份权重，
01:07 内核直接 OOM kill 掉一个 `ray::WorkerDict`（anon-rss 8.6GB）：
`out_of_memory: Killed process (ray::WorkerDict)`。AGENTS.md 里「至少 16 核 / 48GB」这条是对的，
这台机器不满足。

环境本身已经装好并留在盘上（重启可复用）：venv 9.6G、模型 3.8G、数据与 parquet 齐全，
`torch 2.11.0+cu130 / vllm 0.24.0 / verl 0.9.1`，`arch_list` 含 sm_120，单卡 matmul 正常。

### 顺手修掉的 8 个真问题（都已进代码）

1. **`sync.sh` 把 `src/agentic_rl/data/` 也排掉了**：bsdtar 的 `--exclude=data` 匹配**任意一层**
   路径，云上直接 `ModuleNotFoundError: No module named 'agentic_rl.data'`。改成「先列顶层条目
   再喂给 tar」，并加包内自检。
2. **新盘没有 verl 仓库**：`setup.sh` 原来假设 `${ROOT}/verl` 已存在。改成自动下载
   codeload 的 v0.9.1 tarball（GitHub `git clone` 在这台机器上只有几十 KB/s，2.6MB 能卡十分钟）；
   版本号读 `verl/version/version`，没有 `.git` 也能装。
3. **缺 `datasets`**：`verl.trainer.main_ppo` 启动即报 `No module named 'datasets'`，加进 setup 依赖，
   并把自检 import 里带上它。
4. **缺 `python3.12-dev`**：triton 要编 `cuda_utils.c`，报 `Python.h: No such file or directory`。
   已加进 apt 列表。
5. **MATH-500 下载挂死**：hf-mirror 这个文件卡住十分钟只下到 24KB。改从 ModelScope
   （`AI-ModelScope/MATH-500`，900KB/s），并加「行数 < 400 就退出」的校验，避免静默截断。
6. **torch 的 rendezvous 永久挂死**（最坑的一个）：`torchrun` 会给子进程设
   `TORCHELASTIC_USE_AGENT_STORE=True`，这个变量又被 Ray worker 继承；于是 verl 在 worker 里
   `init_process_group` 时 torch 走「我是客户端，去连 elastic agent 的 TCPStore」分支
   （`rendezvous.py:190`，`is_master=False`），而那个服务只存在于 torchrun 自己的 agent 上，
   按 verl 给的 MASTER_PORT 根本没人监听 → 4 个 worker 全部卡在 `_create_c10d_store`，
   GPU 一点不占、日志也不报错。定位方法：`py-spy dump --locals` 看栈 + 看
   `/proc/<pid>/environ`。修法：`export TORCHELASTIC_USE_AGENT_STORE=False`，并用
   `++ray_kwargs.ray_init.runtime_env.env_vars.TORCHELASTIC_USE_AGENT_STORE="False"` 覆盖进 actor。
7. **Ray 的 OOM killer 误杀 actor**（31GB 上）：`RayTaskError(OutOfMemoryError)`。按 A800 的老经验
   设 `RAY_memory_monitor_refresh_ms=0`，并把 object store 压到 2GB。
8. **`invalid device ordinal`**：Ray 默认给每个 actor 设 `CUDA_VISIBLE_DEVICES=<单卡>`，actor 里只有
   device 0，但 verl 的 FSDP engine 用组内 local_rank 去 `set_device(1)`。修法：
   `export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1`。
9. **vLLM 起不来**：Qwen3 的 `max_position_embeddings=40960`，vLLM 按它预留 KV cache
   （4.38GiB > 3.81GiB）。我们的序列最长 1024+2048，加
   `actor_rollout_ref.rollout.max_model_len=4096`（纯推理版 2048）。

### 还没解决的问题

- **31GB 内存**：2 卡 FSDP（actor+ref 两个 worker group，各 2 个进程）+ vLLM TP=2 同时驻留
  ≈ 4×3.4GB 权重 + 优化器/上下文，内核 OOM。换 48GB（16 核 / 48G）应该够，64GB 更稳。
- 换到 48GB 后如果还报 `Total available GPUs 2.0 is less than total desired GPUs 8`，
  说明 `resource_pool_spec` 被拆成了多份（4 个池 × 2 卡）：打印
  `ResourcePoolManager` 收到的 spec，检查 `reward.reward_model.enable_resource_pool` 等开关。
- 单卡路径（NGPU=1 TP=1 ROLLOUT_GPU_MEM=0.25）在修掉 triton/KV cache 之后没再验证；
  32GB 单卡要跑 actor 的 fp32 优化器状态（约 20GB）会很紧，可能要开 param/optimizer offload，
  但 offload 吃内存，和 31GB 的瓶颈叠加，不划算。

### 下次开机的顺序（换 48GB 机器）

```bash
bash scripts/cloud/sync.sh <别名>      # 代码（含本轮修复）
bash scripts/cloud/setup.sh            # 盘保留时 1–2 分钟
bash scripts/cloud/day31.sh            # 2 步冒烟 + mask-debug + 轨迹
```

盘上已装好的 venv 不能跨机器/镜像复用，换机器要重跑 setup（约 30–40 分钟，多为下载时间）。

## 7. 上机记录：2×4090 48G（2026-11-15 凌晨）

机器：共绩/智星云 2×RTX 4090 PLUS 48G、驱动 595.84（CUDA 13.2）、32 核、**94GB 内存**、
196GB 根盘。SSH 别名 `zhixing-2x4090`。

### 结论

**冒烟跑到了「第 1 步 rollout 完成、dump 落盘」，但 actor update 阶段仍然 OOM，正式训练没启动。**
02:34 一次（batch 32）、02:47 一次（batch 16）都是内核 OOM 杀掉 `ray::WorkerDict`，
之后整机失联（sshd 卡在 banner exchange），只能到控制台重启。

内存画像（`mem_monitor.log`，rollout 阶段）：`ray::WorkerDict` ×4 各约 **7GB** 常驻（actor 2 + ref 2），
加 vLLM TP worker、ray 共享内存，稳态 ~59GB；update 阶段冲到 90GB+ 就死。
7GB/worker 远超 1.7B bf16 权重（3.4GB），怀疑还有一份 fp32 master / 优化器状态驻留主机内存。

### 第 1 步 rollout 的真实数字（`inspect_tool_rollout.py`，128 条 = 16 prompt × 8）

| 指标 | 数值 |
|---|---|
| 有工具调用的样本 | **94.5%**（121/128） |
| 平均调用次数 | 1.65 次/条 |
| **执行成功率** | **61.6%**（114/185），至少一次成功 78.9% |
| 首次调用位置（中位） | **0.00** —— 一上来就调工具，几乎不先推理 |
| acc（T=0.7 采样，GSM8K+MATH 混合） | 14.8% |
| 答对组 | 19 条，长度 359 字符，执行成功 **100%** |
| 答错组 | 109 条，长度 1293 字符，执行成功 **57.2%** |

两个立即可见的问题：

1. **模型大量写 numpy**（`import numpy as np`），沙箱只有标准库 → ModuleNotFoundError /
   反复重写 / 5s 超时（`tool_time=5.00s`、`15.01s`）。prompt 里明明写了 stdlib only。
2. **response 频繁撞 2048 上限**（`response=2048 tok` 多条）→ 截断、没 `\boxed{}`、acc 低。
   `max_response_length` 需要 3072。

### 下次的排查顺序（不超过 30 分钟）

1. 先看 verl 的 FSDP 默认：`actor_rollout_ref.actor.fsdp_config.param_offload` /
   `optimizer_offload` 是不是 true（是的话显式关掉，让优化器状态留在显存）。
2. 或者直接单卡跑（NGPU=1 TP=1）：worker 数从 4 降到 2，主机内存减半；
   48G 显存要装 27GB 优化器状态 + vLLM，`gpu_memory_utilization` 降到 0.25。
3. 再不行就换 128GB 内存的机器 —— 1.7B 的 GRPO + 多轮工具在 94GB 上 OOM 不正常，
   但先把上面两条验完再花钱。

### 收尾

- 已把 `/root/results/rollout_dumps/1.jsonl`（373KB，128 条轨迹）和全部日志拉回本地：
  `results/rollout_dumps/`、`results/logs_day31_4090/`。
- 没有 checkpoint（一个 update 都没完成）。
- 实例在 03:43:56 到期（到期删除磁盘），不再续费。

## 8. 上机记录：Colab L4 24GB + 52GB RAM 跑通全链路与 Baseline 1 全量（2026-11-16）

机器：Google Colab NVIDIA L4（23034 MiB 显存）+ 高内存（52 GiB RAM），通过 `bore.pub:43821` 固定端口 SSH 隧道（`scripts/colab/colab_remote.sh`）由本地直接远程托管与定时巡检。

### 8.1 彻底查清 §7「7GB/worker 与 update 阶段 OOM」的根因

通过 `dmesg`（`Out of memory: Killed process (ray::WorkerDict) anon-rss:4.4GB, shmem-rss:27.0GB`）与 `verl` 源码（`verl/workers/engine/fsdp/transformer_impl.py`、`_generated_ppo_trainer.yaml`）定位到两个核心机制：

1. **为什么每个 worker 常驻 ~7GB 且 `update_actor` 时 `shmem-rss` 高达 27.0GB**：
   - `verl v0.9.1` 的 `actor.fsdp_config.model_dtype` 和 `ref.fsdp_config.model_dtype` **默认全是 `fp32`**（`1.72B × 4B = 6.88 GB`），即使只读的 Ref 模型也按 `fp32` 加载；
   - 开启 CPU Offload 时，`CPUOffloadPolicy(pin_memory=True)` 用 `cudaHostAlloc` 分配不可换出的锁页内存（Linux 内核计入 `shmem-rss`）：Actor 的 `fp32` 参数（6.8G）+ `fp32` 梯度（6.8G）+ 第 1 步 `optimizer.step()` 首次惰性分配的两个 `fp32` AdamW 状态（13.6G）= **27.2 GB `shmem-rss`**！
2. **为什么 FSDP1 在 `update_weights` 时爆显存**：
   - `transformer_impl.py:990` 中，FSDP1 在向 vLLM 同步权重前必须调 `load_fsdp_model_to_gpu(self.module)` 把整份模型搬上 GPU 并构造完整 `state_dict()`；
   - 切换为 **`strategy=fsdp2`** 后，`_skip_staging=True`，生成器逐个 DTensor 流式搬运给 vLLM（`update_weights` 仅需 **1.07s**），省去整模型拷贝的 ~6.8GB 峰值显存。
3. **修法与实测对比**：
   - 显式设置 `actor_rollout_ref.actor.strategy=fsdp2`、`actor_rollout_ref.ref.strategy=fsdp2`、`actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16`、`actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16`、`offload_policy=true`、`GPU_MEM=0.22`；
   - 初始化后 GPU 显存从 `13.9 GB` 降至 **`3.01 GB`**，主机内存从 `41 GB` 降至 **`14 GB`**；
   - `update_actor` 峰值 GPU 显存仅 **`9.98 GB` allocated / `16.70 GB` reserved**（23GB L4 余量 >6GB），主机内存峰值 **`44.3 / 52 GB`**，单张 24GB L4 保住 **`TRAIN_BS=32` 同口径**稳稳跑通！

### 8.2 两步冒烟真实数据（`TRAIN_BS=32`，512 条轨迹 = 2 步 × 32 题 × 8）

| 指标 | Step 1 (n=256) | Step 2 (n=256) | 合计 (n=512) |
|---|---|---|---|
| 有工具调用的样本 (`call%`) | 89.5% | **91.8%** | **90.6%** (464/512) |
| 平均调用次数 (`calls`) | 1.30 | 1.24 | 1.27 |
| **工具执行成功率 (`exec%`)** | 73.8% | **82.0%** | **77.8%** (463/595) |
| 至少一次执行成功的轨迹 | 79.7% | 86.3% | **83.0%** (425/512) |
| 混合采样 `acc` (T=0.7) | 19.5% | 15.2% | 17.4% |
| 截断率 (`clip_ratio`, 3072 上限) | **3.1%** | **0.39%** | 远低于 2048 时的 14.8% |
| 单步耗时 (`timing_s/step`) | 622.2s (gen 148s) | **599.2s** (**gen 34.2s**, update 244s, ckpt 214s) | 不含存盘约 **384s/步** |

- **按 `acc` 分层（512 条）**：
  - 答对组（`n=89`）：平均 900 字符，调用 0.84 次/条，**执行成功率 96.0%（72/75）**；
  - 答错组（`n=423`）：平均 1121 字符，调用 1.36 次/条，执行成功率 75.2%（391/520）。
- **`[mask-debug]` 与合并验证**：全部工具观察段确认 `ok: 工具观察段 mask=0`；`finish_colab.sh` 将 `global_step_2` 从 FSDP2 分片合并为 3.3GB HuggingFace 格式仅耗时 **9 秒**。

### 8.3 Baseline 1（Prompt ReAct Agent）全量重跑结果

修复了 `scripts/eval_react.py` 跨轮未复用 `vllm.LLM` 实例及 `VLLM_WORKER_MULTIPROC_METHOD=spawn` 问题后，在 L4 上跑完对齐版（无状态工具说明 + `--max-turns 4`）：

| 数据集 | 题数 | 准确率 (`acc`) | 平均工具调用 (`tool_calls`) | 平均轮数 (`turns`) | 工具报错 (`errors`) | 截断 (`truncated`) | 对比 Zero-shot CoT |
|---|---|---|---|---|---|---|---|
| **GSM8K test** | 1319 | **46.0%** | 1.03 | 2.01 | 21 | 6 | 78.2% → 46.0% (**-32.2 点**) |
| **MATH-500** | 500 | **38.8%** | 1.25 | 2.15 | 51 | 35 | 58.2% → 38.8% (**-19.4 点**) |

结论更加清晰：放宽到 4 轮并明确无状态说明后，基座 1.7B 模型调工具次数从 0.81 升至 1.03–1.25 次/题，但因未经 RL 训练，频繁写出有逻辑错误或不会利用观察结果的脚本，导致两个数据集分别比纯 CoT 低 32.2 和 19.4 个点。这为带工具 GRPO 留出了极强的提升与对比空间。
