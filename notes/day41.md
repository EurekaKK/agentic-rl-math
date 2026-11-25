# Day 41：选择性奖励第一次真跑（140 步）+ verl reward-loop 配置陷阱

日期：2026-11-25（周三）。硬件：Colab G4（RTX PRO 6000，97887 MiB）。训练 140 步约 6 h。

## 0. 一句话

**先修好了一个「奖励根本没生效」的配置陷阱，然后才谈得上跑实验**：修好后同 prompt 对比必须工具集，**base 83.0% → 新 ckpt 98.0%（+15.0）**，而旧的纯准确率 RL 在同类题上是 **54.5%**（调用率 0.02）——但「该不该调工具」这件事**没学会**，模型学成了「无脑全调」。

## 1. 最大的发现：我们的奖励函数从来没被执行过

### 1.1 症状

10 次冒烟，`dump` 里 score 只有 `0.0 / 1.0` 两档，**选择性奖励的负分一条都没有**。同一批日志里 `SELECTIVE_REWARD_WEIGHT=0.2` 明明打出来了。

### 1.2 排查路径（每一步都留了证）

| 步骤 | 检查 | 结果 |
|---|---|---|
| 1 | `configs/*.sh` 里权重是否三处齐全（变量/export/ray_kwargs） | 只补了两处 → 补第三处 |
| 2 | 家族判定是否污染 | **是**：128 条 dump 里 60 条 4 位数乘法被判成 `big_div`（模型自己写的 python 有 `/` 和 `*`）→ 改成从 `extra_info['question']` 判 |
| 3 | 训练日志里 grep `[reward-debug]` | **完全没有** |
| 4 | 改成写文件（Ray actor 的 stderr 不进主日志） | **文件也不存在** |
| 5 | 加**模块 import 级探针**（无条件落文件） | `find / -name reward_probe.txt` → **不存在** |

探针证明：`/content/agentic_rl/src/agentic_rl/rewards/verl_reward.py` **一次都没被 import**。

### 1.3 根因

verl 0.9.1 是新的 **reward-loop 架构**。解析后的配置里写着：

```
'reward': { 'custom_reward_function': {'name': 'compute_score', 'path': None}, ... }
```

我们只设了顶层 `custom_reward_function.path`（legacy 字段），而真正算分的是 `reward.custom_reward_function.path`。`path=None` → **回落到 verl 自带的 gsm8k 判分（只有 0/1）**。

修法（`configs/grpo_tool_qwen3_1_7b.sh`，注意必须是 `++` 才能新增键）：

```bash
  ++reward.custom_reward_function.path="${REPO_ROOT}/src/agentic_rl/rewards/verl_reward.py" \
  ++reward.custom_reward_function.name=compute_score \
```

### 1.4 后果（这条要记进结论里）

**Day 33 那批 RL（旧 `global_step_140`）也是在这个配置下跑的**，所以它训练时用的是纯 0/1 准确率奖励，`0.1×格式分` 和 `w_tool` 从来没进过梯度。Day 34 的「tool reward 权重消融」两组其实奖励完全相同，那张表作废。

反过来这让旧结论更干净：**旧 RL 把工具关掉（调用率 0.02、分数崩到 54.5%）是在一个中立奖励下自己学出来的**，不是被奖励带偏的。

## 2. 第二个问题：奖励在 GSM8K/MATH 上几乎没有信号

修好奖励后先按原计划跑，Step 1 的 dump 一拆：

```
unknown    n=112  调工具 91.1%
big_div    n= 16  调工具 100.0%
```

`long_sum / mod_pow / iterate / big_mul / easy` **一条都没有**。选择性奖励只在这 16 条上生效（12.5%），而且这 16 条本来就 100% 调工具——「该调却没调」在训练分布里根本不存在，没有梯度可学。

### 2.1 混 musttool

新增 `scripts/build_mix_data.py`：`gsm8k_train_tool + math_train_tool + musttool×32` → `mix_train_tool.parquet`，21309 条，musttool 占 30%。

踩到的坑：`extra_info` 是 struct 列，**不同行键不一样 arrow 直接报错**（`Could not convert 'big_div-009' to int64`）——统一按模板补齐所有键（含 `task_family`、`musttool_id`，`index` 用递增整数）。

混完后家族覆盖：该调 23.5%（big_div 10% + long_sum/mod_pow/iterate 各 4.5%），不该调 13.4%。

`TRAIN_FILES` 环境变量可以覆盖 `data.train_files`，launcher 里透传。

## 3. 训练动态（140 步）

`critic/score/mean` 每 20 步均值：

```
步   1- 20  0.661
步  21- 40  0.757
步  41- 60  0.766
步  61- 80  0.795
步  81-100  0.829
步 101-120  0.837
步 121-140  0.833
```

第 80 步后走平。分数档实测出现过 `0.05`（−w/4 惩罚）、`0.1`（格式）、`1.0`（答对）、`1.1`、`1.3`（答对+格式+该调调了）——**奖励三个分量都真的在动**。

## 4. 评测：三个配置，两个 prompt

工具集 musttool 200 题（`data/datasets/musttool.jsonl`），MAX_TOKENS=2048。

### 4.1 同 prompt 对比（默认 ReAct prompt，和训练一致）

| 配置 | 总分 | 调用率 |
|---|---|---|
| base | 83.0% | 1.00 |
| **新 ckpt（sel140mix）** | **98.0%** | 1.00 |

按家族（新 ckpt）：`big_div 93.3 / long_sum 93.3 / mod_pow 100 / iterate 100 / big_mul 100 / easy 100`。

### 4.2 换用 cot_first prompt

| 配置 | 总分 | 调用率 |
|---|---|---|
| base | 79.0% | 0.77 |
| 旧 step140（纯准确率 RL） | 54.5% | **0.02** |
| 新 ckpt（sel140mix） | 79.0% | 0.61 |

按家族（id 前缀是真值，不用文本分类器）：

| 家族 | base | 旧 step140 | 新 ckpt |
|---|---|---|---|
| big_div | 86.7% / 0.63 | 36.7% / 0.00 | 66.7% / 0.33 |
| long_sum | 96.7% / 1.00 | 56.7% / 0.00 | 86.7% / 0.70 |
| mod_pow | 80.0% / 0.80 | 20.0% / 0.13 | 60.0% / 0.70 |
| iterate | 63.3% / 0.00 | 13.3% / 0.00 | 56.7% / 0.00 |
| big_mul | 33.3% / 1.00 | 70.0% / 0.00 | 90.0% / 0.97 |
| easy | 100% / 1.00 | 100% / 0.00 | 100% / 0.82 |

### 4.3 gsm8k（cot_first，1319 题）

新 ckpt 61.9%，调用率 0.89。**同口径基线还没测**，暂时不能下「有没有回退」的判断。

## 5. 结论

1. **奖励修好了，而且它确实有用**：和旧 step140 比，新 ckpt 从 54.5% → 98.0%（同 prompt 口径则是 83.0% → 98.0%）。旧 RL 那种「把工具关掉、整体崩塌」的失败模式被治好了。
2. **但「选择性」没学会**：`easy` 和 `big_mul` 的调用率仍是 1.00，这两个家族是我在奖励里明确扣分的。模型的最优解是「放弃 −0.05 的小钱，去拿 +0.2 和答对的 +1.0」。
3. **权重不对称错了**：不该调的惩罚只有 `w/4 = 0.05`，相对 +1.0 的答题奖励可以忽略。要让它学选择，惩罚必须和收益同量级。
4. **prompt 仍是比 RL 更大的杠杆**：同一个 ckpt，默认 prompt 98.0%，cot_first 79.0%，差 19 点。训练用什么 prompt、评测就必须用什么 prompt，否则测的是错配。
5. **训练集分布决定学不学得会**：纯 GSM8K/MATH 只有 12.5% 样本命中奖励家族，那 140 步基本等于白跑。

## 6. 工程教训（写下来别再踩）

- verl 0.9.1：自定义奖励要设 `reward.custom_reward_function.path`，**顶层那个是 legacy**。改配置前先看启动日志里解析后的配置字典，别信自己的 override。
- Hydra 新增键必须 `++`，单 `+` 直接报 `Could not override`。
- Ray actor 的 stderr **不进训练主日志**，诊断这类问题要么写文件、要么用 import 级探针。
- 训练集是 parquet + struct 列时，不同行键集合必须一致，否则 arrow 报的是 `Could not convert` 这种看不懂的错。
- `dump` 里的 `score` 是**验证批次**写的，不是训练奖励的完整样貌；判断奖励是否生效要看分数档数量（0/1 两档 = 大概率没生效，出现 0.05/0.1/1.3 才是我们的奖励）。

## 7. 下一步

1. 把惩罚拉平：不该调 `−w`（不是 `−w/4`），或改成按家族对称；也可以把家族信息写进 system prompt 给它判断依据。
2. 补 gsm8k 同口径基线（base + 默认 prompt），确认没有回退。
3. 从 Drive 拉回本地存档（tunnel 断在评测后，`/content/results/*sel140mix*` 还在运行时磁盘上，需重连；Drive 上有 `hf/global_step_140` 和 `results/` 汇总）。
4. 值得单独验一次：`big_mul` 上「挂工具 33.3% vs 不挂 90%+」的落差极大，说明乘法题**用工具反而错**——这可能是选择性调用的最强论据。

## 8. 待补/未验证

- gsm8k 同口径基线与回退幅度
- 新 ckpt 在 `easy` 上为什么要调工具（是习惯了，还是 prompt 里的 "Use the tool for arithmetic" 在推它）
- 惩罚拉平后的第二轮 140 步（未跑）
