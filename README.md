# Agentic RL：给 1.7B 数学小模型做工具调用强化学习

用 GRPO 在 Qwen3-1.7B 上训练"会调 Python 工具"的数学推理模型，并把**工具接口带来的收益/成本拆开量化**。
单卡 Colab L4（24 GB）跑训练，verl 0.9.1 + vLLM。

## TL;DR

| | GSM8K (1319) | MATH-500 (500) |
|---|---|---|
| Zero-shot CoT（base） | 78.2% | 58.2%（1024 token 口径） |
| Prompt ReAct Agent（base，4 轮） | 46.0% | 38.8% |
| LoRA SFT（自采样 RFT） | 79.3% | 59.0% |
| 纯推理 GRPO（500 步） | **83.2%** | **62.6%** |
| 带工具 GRPO（140 步，从 base 起步） | 67.2% | 52.4% |
| **冷启动 SFT（253 步）** | **78.6%** | 63.2% |
| **冷启动 SFT + 工具 RL 140 步** | 78.2% | **64.8%** |
| 纯 CoT 天花板（同权重，无工具） | 78.2% | **66.2%** |

三句话：

1. **工具 RL 把自己造成的坑填了**：从 base 直接工具 RL，相对 prompt Agent **+21.2 / +13.6** 点。
2. **但真正的杠杆是冷启动 SFT，不是 RL**：用 base 的正确轨迹合成 4043 条 ReAct 数据做 13 分钟全参 SFT，
   直接把 46.0% / 38.8% 拉到 **78.6% / 63.2%**；在此之上再跑 140 步工具 RL（6.9 小时）只有 **−0.4 / +1.6** 点
   ——训练曲线 reward 全程持平、熵恒为 0.044，RL 确实没东西可学。
3. **工具仍然打不赢"不用工具"**：78.2% / 64.8% vs 纯 CoT 78.2% / 66.2%，MATH 差 1.4 点未过预注册门槛。
4. **损耗可以被分解量化**：MATH 上"工具 schema 在场"和"提示词提到工具"各扣 **4.4 点**，近似可加；
   GSM8K 上只靠改提示词就能收回 10.3 点。

## 1. 诊断阶梯（核心图表）

全部是**同一份 `global_step_140` 合并权重**，只改评测配置，不重新训练：

| 设置 | GSM8K | MATH-500 | 工具调用均值 |
|---|---|---|---|
| 默认 ReAct + 工具 schema（主实验） | 67.2% | 52.4% | 0.78 / 0.88 |
| **base（未训练）+ `cot_first`** | **74.9%** | **52.2%** | 0.46 / 0.51 |
| `plan_first`（先写已知/所求/算式顺序） | 71.5% | 52.8% | 0.95 / 1.00 |
| `selective`（再加「小算术不值得调工具」） | 72.6% | 52.2% | 0.72 / 0.78 |
| `cot_first`（连续长 CoT，只在算不动处插工具） | **77.5%** | 56.6% | 0.40 / 0.36 |
| `cot_first` + **不注入 schema** | 78.9% | 61.8% | 0.01 / 0.03 |
| 纯 CoT（干净提示词，无 schema） | 78.2% | **66.2%** | 0 / 0 |

### 2×2：把损耗拆成两个独立来源

| | 有 schema | 无 schema |
|---|---|---|
| `cot_first` 文字 | 77.5 / 56.6 | 78.9 / 61.8 |
| 干净 CoT 文字 | 75.6 / 61.8 | 78.2 / 66.2 |

（格内为 GSM8K / MATH-500）

- **MATH**：schema −4.4 点，提示词提到工具 −4.4 点，叠加实测 −9.6 点（交互项 −0.8）→ **近似可加**。
- **GSM8K**：schema 单独只值 −2.6 点，而 `cot_first` 那段文字把它吸收掉了（77.5 甚至高于干净文字的 75.6）。

**提示词 vs 训练：谁在起作用**（同一套接口与判分器）：

| 配置 | GSM8K | MATH-500 |
|---|---|---|
| base + 原始 ReAct | 46.0% | 38.8% |
| base + `cot_first`（未训练） | 74.9% | 52.2% |
| step140 + `cot_first` | 77.5% | 56.6% |
| base + 纯 CoT（天花板） | 78.2% | 64.2% |

→ GSM8K 的 29 点缺口里 **28.9 点由提示词解释、RL 只占 +2.6**；MATH 上 RL 有 +4.4 的真实贡献，但总量仍低于「不用工具」。

结论：**不是"工具不好用"，是"挂工具这个形式"改变了模型的推理分布**。分水岭在于推理链长度——
GSM8K 的链条短，提示词能救回来；MATH 的长推导一旦被"随时可能调工具"的语境打散就回不来。

## 2. 同题配对：损耗发生在哪一步

按"这道题实际调了几次工具"切开，再看**同一批题**在纯 CoT 下的正确率（默认 ReAct 设置）：

| 子集 | GSM8K 工具模式 | 同题纯 CoT | Δ |
|---|---|---|---|
| 没调工具（n=337） | 74.2% | 78.9% | **−4.7** |
| 调了 1 次（n=962） | 65.8% | 78.0% | −12.2 |
| 调了 2+ 次（n=20） | 15.0% | 75.0% | −60.0 |

**关键在第一行**：一次工具都不调，只要 system prompt 是工具版，就低 4.7 点（MATH 是 9.5 点）。
即"格式税"先于"调用税"存在。换成 `cot_first` 后，GSM8K「调 1 次」子集变成 **+0.4** —— 工具不再亏。

## 3. 一个被顺带发现的测量问题

评测端单轮上限 `MAX_RESPONSE_TOKENS=1024`，而训练端 `max_response_length=3072`。MATH 的长解因此被截断：

| 权重 | @1024 | @2048 | 差 |
|---|---|---|---|
| base | 58.2% | 64.2% | +6.0 |
| 带工具 RL step140（无工具） | 57.6% | 66.2% | +8.6 |

**所以本仓库的 MATH 数字有两种口径**：1024（四组对比沿用，内部可比）与 2048（诊断实验）。
混着比会出错——这是论文/简历里必须标注的一条。

## 4. 训练配置（可复现）

- **基座**：Qwen3-1.7B，`enable_thinking=false`（和 CoT baseline 可比）
- **数据**：GSM8K train（7473）+ MATH-lighteval train（7436）→ verl parquet，`extra_info.index` 保证同题分组
- **GRPO**：n=8，train batch 32 prompts，mini-batch 16，lr 1e-6，KL coef 0.01（`low_var_kl`），T=0.7，top_p=0.8，`loss_agg_mode=token-mean`
- **奖励**：`1.0 × 答对 + 0.1 × 格式`（格式分只认合法 `\boxed{}`；歧义答案直接 0）
- **工具**：Python 沙箱子进程，5 s / 1024 MB / 1200 字符输出预算；无状态；最多 4 个 assistant 轮
- **步数**：140 步，单卡 L4 **~600 s/步**（≈23 h，分 3 段跑，每段从合并后的 HF 权重重启）

## 5. 工程细节（这部分最花时间）

| 问题 | 现象 | 解法 |
|---|---|---|
| FSDP1 + fp32 + offload | 24 GB 卡上 host 内存顶到 45+ GB，`update` 阶段 OOM | 换 **FSDP2 + bf16**：权重按 DTensor 逐张量流式同步给 vLLM，省 ~17 GB 内存、~11 GB 显存 |
| Ref 前向慢 | 一次 317 s | 开 `use_dynamic_bsz`（16384 tokens/GPU），去 padding → **19 s** |
| 多轮 loss mask | 工具观察段把 loss 带偏 | `response_mask`：assistant=1、`role: tool` 的 observation=0；mask=0 只屏蔽该位置的梯度，文本仍在 attention 上下文里 |
| 分段续训 | 47–52 GB 机器上直接反序列化 21 GB 优化器状态会崩 | 停训 → `verl.model_merger merge` 出 3.4 GB HF 权重 → 重启用它做新 ref |
| 评测上下文超长 | 一条 4097 token 的轨迹直接抛 `VLLMValidationError`，打死整份 500 题评测 | `--max-model-len` 抬到 8192；已知遗留：评测层还没做单条容错 |

## 6. 诚实的失败与修正清单

1. **`--max-turns 1` 不是"禁止调工具"**：模型照样在 74% 的题上发起调用，但一轮之后 observation 回不来，GSM8K 只剩 19.1%。量到的是"截断的 ReAct"。正确做法是换 prompt（`zeroshot_ckpt`）。
2. **最初用题内 DiD 判断"MATH 上工具是正资产（+7~9 点）"**：干预实验一做就翻了（实际 −13.8）。观测数据压不住选择偏差。
3. **"多调工具"不是病灶**：`plan_first` 把调用抬到 0.95 反而涨分；真正的病灶是"不先建模就抢跑写代码"。
4. **评测口径不一致**：1024 与 3072 混用导致 MATH 全线低估 6–8.6 点，已在其后所有实验里固定 2048。
5. **把 1024 口径的 46.0% 直接和 2048 口径的 ckpt 数字相减**：直到 2026-11-27 才补齐同口径重测（§7.7），真实增益是 **+17.0 / +8.4**。
6. **算调用率时字段名写错**：`num_tool_calls` 写成了 `tool_calls`，`get()` 默默返回 0，误得出「fp16 会让工具调用失效」的错误结论。

## 7. 复现

```bash
# 单测（本地，纯 CPU）
python -m pytest tests -q          # 212 passed / 1 skipped

# 打包上云（代码 + 数据，不含模型）
bash scripts/colab/make_bundle.sh

# 开卡 + 装环境 + 拉权重 + 跑评测格（断点续跑，每格跑完立即拉回本地）
bash scripts/colab/run_day42.sh

# 只看卡的状态 / 手开一张（会打印真实失败原因 NO_RUNTIMES 等）
python3 scripts/colab/runtime.py list
python3 scripts/colab/runtime.py create A100/STANDARD   # 或 T4/HIGHMEM

# 训练（140 步，带工具）
STEPS=140 TRAIN_BS=32 SAVE_FREQ=25 bash /content/agentic_rl/scripts/colab/train_colab.sh

# E8：对称惩罚（不该调却调了扣满 w，而不是 w/4）
STEPS=140 TRAIN_BS=32 SAVE_FREQ=20 SELECTIVE_REWARD_WEIGHT=0.2 SELECTIVE_PENALTY_RATIO=1.0 \
  TRAIN_FILES=/content/agentic_rl/data/processed/mix_train_tool.parquet \
  RUN=grpo_tool_e8 bash /content/agentic_rl/scripts/colab/train_colab.sh

# 评测（全量，4 轮，tok2048）
MAX_TOKENS=2048 bash /content/agentic_rl/scripts/colab/eval_colab.sh tool gsm8k global_step_140
MAX_TOKENS=2048 bash /content/agentic_rl/scripts/colab/eval_colab.sh tool math  global_step_140
```

评测集不在仓库里：`data/processed/*.parquet` 与 `data/datasets/*.jsonl`（`gsm8k_test` / `math500_test` /
`musttool`）由 `make_bundle.sh` 一起打包，或按 `scripts/cloud/setup.sh` 里的 URL 现下。
Colab 上读 Drive 需要把目标目录设为「知道链接的任何人」，然后用
`scripts/colab/fetch_drive.py --manifest`（Colab 的 IP 列目录会被 Drive 404 限流，必须按 file id 下）。

诊断实验的脚本：`run_s1.sh`（无工具干预）、`run_s15.sh`（prompt 变体）、`run_s16.sh`（长 CoT 形态）、
`run_s17.sh`（schema 隔离）、`run_s18.sh`（2×2 补齐）。结论与分析全部在 `notes/day34.md`。

## 7.5 最重要的发现：工具的价值取决于任务类型

在自建「必须用工具」的 200 题集上（大数乘除、长串求和、模幂、递推，另含两位乘法控制组）：

| 配置 | acc | 工具调用均值 |
|---|---|---|
| base + 纯 CoT（无工具） | 58.5% | 0.00 |
| base + 连续解（有工具） | **79.5%** | 0.78 |
| **step140 + 连续解（旧主方法权重）** | **55.5%** | **0.01** |

- **工具在这类题上净正 +21 点**（base 无工具 58.5 → 挂工具 79.5）。
- 但**工具 RL 过的模型把工具关掉了**（调用率 0.78 → 0.01），难题全部心算，acc 反而掉到 55.5%。
- 控制组 `easy`（两位乘法）C 仍有 98%——证明不是模型坏了，是**它选择不调**。

**最终结论**：工具的价值取决于任务类型；而「选择性调用」被 RL 过度优化后，会把该用工具的地方也关掉。
这和 §1 的推理任务损耗是同一件事的两面。

## 7.6 选择性奖励：修好了崩塌，没学会选择（2026-11-25）

想直接奖励「该调就调、不该调就别调」：按题目家族给 ±w（该调没调 −w，不该调却调了 −w/4）。
跑到一半发现**奖励从来没生效过**——verl 0.9.1 是 reward-loop 架构，自定义判分要设
`reward.custom_reward_function.path`，而仓库里只设了 legacy 的顶层 `custom_reward_function.path`
（解析后是 `path: None` → 回落到 verl 自带 gsm8k 判分，只有 0/1）。
加 import 级探针后确认 `verl_reward.py` 一次都没被加载。**因此 Day 33 那批 RL（旧 step140）训练时用的也是纯 0/1 奖励**，
Day 34 的 tool-reward 消融两组奖励其实相同，那张表作废。

修好后把 musttool 混进训练集（30%，纯 GSM8K/MATH 只有 12.5% 样本命中奖励家族，没有梯度），
G4 跑 140 步，`critic/score/mean` 0.661 → 0.833（第 80 步后走平）。评测（musttool 200 题）：

| 配置（同 prompt） | acc | 调用率 |
|---|---|---|
| base + 默认 ReAct prompt | 83.0% | 1.00 |
| **新 ckpt（选择性奖励 140 步）** | **98.0%** | 1.00 |

| 配置（cot_first prompt） | acc | 调用率 |
|---|---|---|
| base | 79.0% | 0.77 |
| 旧 step140（纯准确率 RL） | 54.5% | 0.02 |
| 新 ckpt | 79.0% | 0.61 |

- **崩塌修好了**：旧 RL 的 54.5% / 0.02 次调用 → 新 ckpt 98.0%（同 prompt 口径 base 83.0%）。
- **但选择性没学会**：`easy`、`big_mul` 的调用率仍是 1.00。惩罚只有 `w/4 = 0.05`，
  相对「答对 +1.0」「该调 +0.2」可以忽略，模型的最优解就是无脑全调。
- **prompt 仍是比 RL 更大的杠杆**：同一 ckpt，默认 prompt 98.0% vs cot_first 79.0%，差 19 点。
  训练和评测的 prompt 必须一致，否则测的是错配。

## 7.7 同口径重测 + 方差底：先把钥匙校准再谈结论（2026-11-27）

之前所有「主方法 vs baseline 1」的对比都是**跨口径**的：baseline 1（46.0% / 38.8%）跑在
`max_tokens=1024` + `max_model_len=4096`，而选择性奖励那批 ckpt 跑在 2048 + 8192。
这批把两边拉到同一口径（**A100/bf16、tok2048、ctx8192、默认 ReAct prompt**）：

| 数据集 | base | 带工具 GRPO（sel140mix） | Δ | 调用率 |
|---|---|---|---|---|
| GSM8K 全量 1319 | 46.7% | **63.7%** | **+17.0** | 0.97 → 0.81 |
| MATH-500 | 39.4% | **47.8%** | **+8.4** | 0.86 → 0.75 |

**方差底（一直缺的那一项）**：同一配置重跑三次 63.68 / 64.44 / 63.84 → **同机 stdev 0.39**；
换机器+换精度（T4/fp16）再偏 0.75 点。所以 **±2.6、±4.4 这类结论的噪声地板约 0.4（同机）/1.1（跨机）**，
站得住。

### 顺带证伪了一个 prompt 块捷

想着不重训、只把「什么算必须调工具」写进 system prompt（`family_hint`）就能压掉过度调用。
musttool 200 上（A100/bf16）：

| 配置 | acc | 调用率 |
|---|---|---|
| ckpt + 默认 prompt | **99.0%** | 1.00 |
| ckpt + `family_hint` | 92.5% | 0.83 |

按家族拆开才看得到真相：`easy` 只从 1.00 降到 0.92，而 **`long_sum` 被压成 0 次调用、
准确率 100% → 50%**。**prompt 只是在家族之间搬运气量，不是真学会选择**，总分 99.0 → 92.5 反而倒退。
⇒ 选择性调用只能靠训练（E8：惩罚从 `−w/4` 提到 `−w`），代码开关是 `AGENTIC_RL_SELECTIVE_PENALTY_RATIO`。

## 8. Limitations

- **只有 1.7B**，且没有做冷启动 SFT。ReTool 那类工作先合成"思考+代码"轨迹做 SFT 再上 RL，本仓库跳过了这一步——这正是它没跑赢纯 CoT 的最可能原因。
- **单卡 L4 只跑了 140 步**（纯推理 GRPO 跑了 500 步），曲线到第 140 步仍在涨，没有收敛。
- **MATH 存在两种 token 口径**（见 §3），跨口径比较无效。
- **纯推理 GRPO 与 SFT 的合并权重未归档**，无法按 2048 口径重测。
- 评测层无单条轨迹容错，一条超长样本会中断整份评测。

## 9. 如果只有一分钟

> 我用 GRPO 在单卡上训了 Qwen3-1.7B 的工具调用能力。同口径（tok2048）下它把 prompt Agent 的 46.7% 拉到 63.7%
> （+17.0），MATH 从 39.4% 到 47.8%（+8.4），同机重跑标准差 0.39 点。
> 但进一步做干预实验后发现，这个数字仍然低于同权重"不用工具"的 78.2%——于是我把工具的成本拆成了两个可量化来源
> （工具 schema −4.4、提示词提到工具 −4.4，MATH 上近似可加），并给出分题型策略：
> GSM8K 用连续长 CoT + 按需调用（77.5），MATH 干脆不用工具（66.2）。
> 另外证伪了"只改 prompt 就能学会选择性调用"：它能压低总调用率，代价是某个题型直接不再用工具。
> 工程上主要解决的是 24 GB 卡上的 FSDP2/bf16 内存布局、多轮 loss mask、以及一条坏样本会打死整份评测的容错问题。
