# Day 22：读 verl 的 GSM8K GRPO 示例

文件在 `third_party/verl-read/`（gitignored），用 `learn/day22_verl/fetch_verl.sh` 重拉。

## 读到的四个环节

### 1. 数据格式（parquet 的一行）

`examples_data_preprocess_gsm8k.py` 的 `process_fn`：

```python
{
  "data_source": "openai/gsm8k",
  "prompt": [{"role": "user", "content": 题面 + "#### 收尾"}],
  "ability": "math",
  "reward_model": {"style": "rule", "ground_truth": "18"},   # 抽取后的答案
  "extra_info": {"split": "train", "index": 0, "answer": 原始答案, "question": 原题},
}
```

- `ground_truth` 存**抽取后**的答案：判分只需比对最终答案，抽取在离线做一次，
  比每次 rollout 重复解析便宜，也统一了格式；
- `style: "rule"` = 规则判分，不需要 reward model；
- `extra_info.index` 是**同题分组**的 key：rollout 后 `repeat(n, interleave=True)`
  把它复制成 `[0,0,0,0,0,1,1,1,1,1]`，advantage 靠它把同一道题的 G 条归到一组
  （`core_algos.py:299`）。忘了写默认是 0，整个 batch 会变成一组，**不报错但训练信号错**。

### 2. Reward 落到 token

`naive.py:153`：`reward_tensor[i, valid_response_length - 1] = reward` ——
**只有最后一个有效 token 拿到分数，其余全是 0**。advantage 之后才广播：
`core_algos.py:329` 的 `scores.unsqueeze(-1) * response_mask`。

判分函数在 `verl_utils_reward_score_gsm8k.py`：

| 情况 | strict 模式返回 |
|---|---|
| 没写 `#### 数字` | 0 |
| 抽到了但答案错 | `format_score`（默认 0.0） |
| 抽到了且对 | `score`（默认 1.0） |

`naive.py:130` 只传 4 个参数（data_source/solution_str/ground_truth/extra_info），
所以 `method` / `format_score` 走模块默认；要改得挂自定义 reward：
`verl_trainer_config_reward_reward.yaml` 的 `custom_reward_function.path`（Day 23 用）。

### 3. Advantage

`core_algos.py:267` `compute_grpo_outcome_advantage`，和 Day 21 推的一致，三个工程细节：

- `epsilon=1e-6` 加在 std 上，std=0 时 advantage 为 0（不除零、也不产生梯度）；
- 组大小 1 特殊处理（mean=0, std=1）；
- `norm_adv_by_std_in_grpo` 开关，False 就是 Dr. GRPO 的改法。

### 4. 超参

| 参数 | 示例值 | 含义 | 我们 2×4090 + 1.7B 怎么改 |
|---|---|---|---|
| `rollout.n` | 5 | 组大小 G | 先 8（显存够就 8，不够 4） |
| `train_batch_size` | 512 | 每步 **prompt** 数 | 64–128（2560→512–1024 条序列） |
| `ppo_mini_batch_size` | 256 | 每个 mini-batch 的 **prompt** 数（代码里 ×n） | 32–64 |
| `max_prompt_length` | 1024 | | 512（我们的题面更短） |
| `max_response_length` | 1024 | | 1024（和 config.py 对齐） |
| `kl_loss_coef` | 0.001 | 论文的 β | 先 0.001 |
| `ppo_epochs` | 1 | | 1 |
| `loss_agg_mode` | `token-mean` | 不按序列长度归一 | **不要改**（Dr. GRPO 的长度偏差修法） |
| `actor.optim.lr` | 1e-6 | | 1e-6 起步 |

具体数字等 Day 24 冒烟后按显存再定。

## 五个问题（自己的答案 + 修正）

1. **ground_truth 为什么存抽取后的答案**：可以直接和模型输出比对得到 reward。
   补充：抽取在数据侧做一次，rollout 侧不用重复解析；也统一了 `#### 18` 和 `18` 的格式。
2. **reward 落在哪**：最后一个有效 token，其余 0；reward 稀疏，advantage 之后广播到每个 token。✅
3. **epsilon 干什么**：防止 std=0 时除零。补充：此时 `(r−mean)/(0+ε)=0`，advantage 全 0，
   这一组不产生梯度——不是“勉强算一下”，而是**有意让它没有信号**。
4. **KL in reward vs KL in loss**：`use_kl_in_reward=True` 是 Eq (2)（KL 塞进 reward，
   advantage 依赖 θ）；`use_kl_loss=True` 是 Eq (3)（KL 直接进 loss）。示例用后者。✅
   注意两个都 False 时连 reference model 都不会加载（没有约束）。
5. **batch 的关系**：一开始算成 10 个 mini-batch，**错**。`ppo_mini_batch_size` 的单位是
   **prompt**，`ray_trainer.py:1353` 会 `× rollout.n`：512 prompt ×5 = 2560 条序列，
   mini-batch = 256 prompt ×5 = 1280 条序列 → **2 个 mini-batch**（`ppo_epochs=1` 时
   每步 2 次梯度更新）。

## 顺带搞清的两个偏差（Dr. GRPO，arXiv 2503.20783）

**长度偏差**：序列内除以 `|o_i|` 让短回答的每个 token 权重变大（长度 10 vs 100 差 10 倍）。
原文：答对时短回答被强化得更狠 → 偏向简短；答错时长回答惩罚被摊薄 → 不怕啰嗦。
verl 默认 `loss_agg_mode: token-mean` 已修（按全 batch token 数平均）。
多轮工具轨迹长度差 7 倍，这条对我们更要紧。

**难度偏差**：按组内 `std(r)` 归一化，低方差组（太简单/太难）权重被放大。我们的 reward 是
二值的，G=8 时 std 只在 0.331–0.5 之间，最多放大 1.5 倍（1/8 或 7/8 对 vs 4/8 对），
比 reward model 的连续分（std 可能 0.02，放大 25 倍）温和。结论：主实验跟默认除 std，
消融里再试 `norm_adv_by_std_in_grpo=False`。

## 明天（Day 23）

数据预处理 + reward 函数：

1. `GSM8K train + MATH-lighteval train → parquet`（字段照抄今天看的格式，`extra_info.index` 必须写）；
2. `rewards/verl_reward.py` 填 `compute_score(data_source, solution_str, ground_truth, extra_info)`，
   `score = 1.0*correct + 0.1*format_ok`，返回 dict 让 acc/format 分开记日志；
3. 用 Day 16 的 fixtures + Day 19 的真实轨迹写单测（截断、双答案、空 boxed）。
