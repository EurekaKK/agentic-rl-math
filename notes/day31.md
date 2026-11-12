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
