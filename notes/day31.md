# Day 31（工作日准备）：冒烟前把 mask 这条链路搞清楚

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

冒烟日志里期望看到：

```text
[mask-debug] sample 1: turns=2 tool_calls=1 response=612 tok (mask=1: 480, mask=0: 132, segments=3)
  mask=1 n=352 | <|im_start|>assistant ...
  mask=0 n=132 | <|im_start|>tool <tool_response> ...
  mask=1 n=128 | ...
  ok: 工具观察段 mask=0
```

出现 `!!! 调用了 N 次工具，但 mask 全为 1` 就停下，别开正式训练。

## 3. 周末 checklist（约 2 小时，2×4090）

```text
0:00  开机，nvidia-smi + 内存，确认数据盘还在
0:05  本地 tar → scp → 解包（不含 data/checkpoints/results/third_party）
0:10  python scripts/build_tool_data.py --dataset all --out-dir /root/data/processed
0:25  冒烟：STEPS=2 MASK_DEBUG=1 DUMP_DIR=/root/results/rollout_dumps bash configs/grpo_tool_qwen3_1_7b.sh
      看 [mask-debug]、看 tool_calls 指标、看 reward 有没有 0.1 的格式分
0:40  python scripts/inspect_tool_rollout.py /root/results/rollout_dumps --show 2
      人工确认：<tool_call> 有 <tool_response> 回应；第二轮 assistant 用上了 observation
0:50  baseline 1 全量重跑（旧 prompt 的 56.0% 作废），tmux 里跑，约 50 分钟
1:40  两件事都通过 → 正式训练：
      STEPS=300 bash configs/grpo_tool_qwen3_1_7b.sh   # tmux，约 11h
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
