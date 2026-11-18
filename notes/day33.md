# Day 33：带工具 GRPO（Step 0 → 140）全量评测与四组对比

全部在相同评测脚本（`eval_react.py`, greedy, `--max-turns 4`, 无状态工具 prompt）与相同全量测试集（GSM8K 1319 题 + MATH-500 500 题）下跑完。合并后的 HF 权重已归档至 Google Drive `MyDrive/agentic_rl/hf/`（`global_step_20 / 40 / 100 / 120 / 140`），明细在 `results/colab/results/`。

## 一、带工具 GRPO 随训练步数演化（全量评测）

| Checkpoint | GSM8K (1319) | MATH-500 (500) | 工具调用均值 (G/M) | 平均轮数 (G/M) | 工具报错数 (G/M) | 截断数 (G/M) |
|---|---|---|---|---|---|---|
| Step 0（Prompt ReAct） | 46.0% | 38.8% | 1.03 / 1.25 | 2.01 / 2.15 | 21 / 51 | 6 / 35 |
| Step 40 | 51.5% | 43.2% | 0.98 / 1.15 | 1.97 / 2.08 | 14 / 38 | 4 / 34 |
| Step 100 | 61.3% | 48.2% | 0.87 / 0.97 | 1.85 / 1.91 | 17 / 33 | 5 / 46 |
| Step 120 | 63.4% | 49.0% | 0.78 / 0.92 | 1.77 / 1.87 | 9 / 24 | 4 / 43 |
| **Step 140** | **67.2%** | **52.4%** | **0.78 / 0.88** | **1.77 / 1.84** | **9 / 20** | **3 / 36** |
| **总提升 (0 → 140)** | **+21.2 点** | **+13.6 点** | **-24% / -30%** | **-0.24 / -0.31** | **-57% / -61%** | **-3 / +1** |

## 二、分层分析：模型学会了「何时调工具」和「怎么写对代码」

按「是否调用工具（`num_tool_calls == 0` vs `> 0`）」拆解每一步的评测明细：

| 阶段 | GSM8K 不调工具占比 & acc | GSM8K 调工具占比 & acc | MATH 不调工具占比 & acc | MATH 调工具占比 & acc |
|---|---|---|---|---|
| Step 0 | 4.4% (62.1%) | 95.6% (45.3%) | 15.6% (21.8%) | 84.4% (41.9%) |
| Step 40 | 8.5% (67.9%) | 91.5% (50.0%) | 18.4% (26.1%) | 81.6% (47.1%) |
| Step 100 | 18.6% (68.2%) | 81.4% (59.7%) | 29.6% (37.8%) | 70.4% (52.6%) |
| Step 120 | 24.8% (74.6%) | 75.2% (59.7%) | 32.6% (41.7%) | 67.4% (52.5%) |
| **Step 140** | **25.5% (74.2%)** | **74.5% (64.8%)** | **33.6% (42.3%)** | **66.4% (57.5%)** |

两个清晰结论：
1. **选择性调用（Adaptive Tool Use）**：无需外部干预奖励，纯靠最终结果正确率驱动，模型自己学会了在简单题上少调工具（GSM8K 不调工具比例 `4.4% → 25.5%`，且这批不调工具题准确率达 `74.2%`）；
2. **代码与观察利用能力大幅增强**：真正需要调用 Python 的题目准确率同步大涨——GSM8K `with_tool` 从 `45.3% → 64.8%`（**+19.5 点**），MATH-500 `with_tool` 从 `41.9% → 57.5%`（**+15.6 点**），代码报错数分别减少 **57%** 和 **61%**。

## 三、四组大对比与面试级解释

| 方法 | GSM8K | MATH-500 | 工具调用 | 关键结论 |
|---|---|---|---|---|
| Zero-shot CoT（无工具基座） | 78.2% | 58.2% | – | 基座裸推理能力已经较高 |
| LoRA SFT（无工具 RFT） | 79.3% | 59.0% | – | 单轮自采样 SFT 提升有限（+1.1 / +0.8） |
| 纯推理 GRPO（500 步） | **83.2%** | **62.6%** | – | 无分布切换代价，500 步稳定提升 |
| Prompt ReAct Agent（Baseline 1） | 46.0% | 38.8% | 1.03 / 1.25 | 1.7B 零训练强行套 ReAct 暴跌 32.2 / 19.4 点 |
| **带工具 GRPO（140 步）** | **67.2%** | **52.4%** | **0.78 / 0.88** | **相对 Prompt Agent 暴涨 +21.2 / +13.6**；但仍低于 CoT 11.0 / 5.8 点 |

**为什么 140 步带工具 GRPO 依然低于 Zero-shot CoT（67.2% vs 78.2%）？**
- **分布切换与冷启动代价**：基座 Qwen3-1.7B 在 GSM8K 上原本能靠 CoT 做对 78.2%，但强制挂上工具 schema 后掉到 46.0%（主要病灶是「零思考抢跑写错脚本，再盲信工具输出的错误数值」）。140 步冷启动 GRPO 已经把差距从 -32.2 点追回大半到 -11.0 点（MATH 从 -19.4 点追回至仅差 -5.8 点，且 120→140 仍在 +3.8 / +3.4 点/20步 的快速上升通道中）。
- **算力与步数差异**：纯推理 GRPO 训了 **500 步**，而带工具 GRPO 受限于单卡 L4 速度只训了 **140 步**，且没有先做多轮 Tool-SFT 冷启动（ReTool 论文也是先合成思考+代码轨迹 SFT 再上 RL）。

这也为后续 **Day 34 消融** 和 **Day 36 案例分析** 提供了明确的切入点。

---

## 四、Day 34 消融代码已就绪（待上机跑）

在暂停下一轮上机前，先把 `TOOL_REWARD_WEIGHT` 奖励塑形链路与测试在本地改完并验证通过：

- `src/agentic_rl/config.py` 与 `src/agentic_rl/rewards/verl_reward.py`：
  - `compute_score` 每次调用实时读取 `AGENTIC_RL_TOOL_REWARD_WEIGHT`（默认 `0.0`），公式为 `1.0 × acc + 0.1 × fmt + w_tool × tool_used`；
  - `tool_used` 在整条轨迹至少出现 1 次真实 `exit_code=0` 时记为 `1.0`（按有无而非次数叠加），并向 `reward_extra_info` 上报 `tool_used`、`tool_calls_obs`、`tool_successes` 便于监控是否出现无脑调工具刷分（Reward Hacking）。
- `src/agentic_rl/agent/parse.py` 与 `scripts/inspect_tool_rollout.py`：
  - 抽出共享 `extract_tool_outcomes`，匹配 `<observation>` 头时自动跳过落在 `<tool_call>...</tool_call>` 块内部的伪装字符串；
  - **已知边界**：`NaiveRewardManager` 只把拼接纯文本 `solution_str` 传给 `compute_score`，若模型在 `<tool_call>` 外的普通正文硬写假 `<observation>` 头则正则难以区分，彻底防作弊需在 Reward Manager 读取 `role: tool` / `response_mask==0` 边界或由 `tool_rewards` 透传。
- `configs/grpo_tool_qwen3_1_7b.sh` 与 `tests/test_verl_reward.py`：透传 `TOOL_REWARD_WEIGHT` 至 `ray_init.runtime_env.env_vars`，并补充单测验证开关行为、失败不加分与 `<tool_call>` 内伪造字符串过滤。

## 五、本阶段工程与后训练核心复盘（面试笔记）

1. **多轮 Loss Mask**：`assistant` 位置 `response_mask=1`，沙箱 `<observation>`（`role: tool`）及模板边界 `response_mask=0`。`mask=0` 只屏蔽该位置自身的 `logits.grad`（不教模型生成沙箱返回），但观察文本仍留在前向 attention 上下文中指导后续推理。
2. **为什么 `fp32 + offload` 炸 48GB 内存而 `fsdp2 + bfloat16` 稳**：`verl v0.9.1` 默认 `model_dtype=fp32`（1.72B 单份 `6.88 GB`），开 `CPUOffloadPolicy(pin_memory=True)` 后第 1 步 `optimizer.step()` 惰性分配 `fp32` 参数/梯度/AdamW 一二阶动量共 4 份状态，锁定约 `27 GB` 不可换出 `shmem-rss` 内存；`fsdp2` 改按 DTensor 逐张量流式同步给 vLLM（`1.07s`），省去 FSDP1 整模 `load_fsdp_model_to_gpu` 峰值，配合 `bfloat16` 将内存稳在 `~45 GB`。
3. **Resume 内存墙**：FSDP 训练 checkpoint 含完整 `fp32` 优化器状态（约 `21 GB`），在 47–52GB 内存机上直接反序列化会与 Ray/vLLM/Ref 叠加冲破内存墙；只能停训后用 `verl.model_merger merge` 合并为 `3.4 GB` 纯 HF 权重重启（Ref 模型随之刷新，客观上使 KL 在第 40、100 步台阶回落）。
4. **吞吐优化（`use_dynamic_bsz=true`）**：多轮轨迹长度方差大，固定 micro-batch 会产生大量 `<PAD>` 空转并卡死并行度；开启去 padding + 按 `16384` tokens/GPU 动态装箱后，Ref 前向计算曾从 `317s` 压到 `19s`。
5. **版本与云端选型经验**：`verl v0.9.1` 源码硬检查 `vllm >= 0.18.0`（锁定 `torch==2.11.0` `cu130`/`cu128`），因此**不能使用驱动仅支持 CUDA 12.4（如 `550.x`）的云实例镜像**；且国内云主机若被限速 `400–700 KB/s`，从零拉环境+模型极耗机时，后续优先用预装环境高速源或 Colab（已封装 `colab-stable-training` 技能与 `--exclude="hf_*"` 同步修复）。
