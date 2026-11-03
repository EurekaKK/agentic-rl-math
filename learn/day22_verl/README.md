# Day 22：读 verl 的 GSM8K GRPO 示例

目标：把 Day 21 推的公式和 verl 的代码/配置一一对上——**数据怎么存、reward 怎么给、
advantage 怎么算、超参怎么设**。今天只读，不跑训练（训练在 Day 24）。

## 0. 文件已经在了

`third_party/verl-read/` 里已经有 v0.9.1 的 7 个文件（被 .gitignore 忽略，不会进仓库）。
换机器或换版本时才需要重拉：

```bash
bash learn/day22_verl/fetch_verl.sh          # 默认 v0.9.1
```

## 1. 数据格式（15 分钟）

`third_party/verl-read/examples_data_preprocess_gsm8k.py`（105 行）——看 `process_fn` 构造的字典：

```python
{
  "data_source": "openai/gsm8k",
  "prompt": [{"role": "user", "content": question + " " + 指令}],
  "ability": "math",
  "reward_model": {"style": "rule", "ground_truth": "18"},
  "extra_info": {"split": "train", "index": 0, "answer": 原始答案, "question": 原题},
}
```

这五行就是 parquet 的全部格式。注意：

- `ground_truth` 是**抽取后的答案**（`#### 18` → `18`），不是原始答案全文；
- `style: "rule"` 说明用规则判分，不需要 reward model；
- `extra_info.index` 是**组内配对的 key**：GRPO 靠它把同一道题的 G 条采样归到一组。

## 2. Reward 怎么落到 token 上（15 分钟）

`verl_workers_reward_manager_naive.py`（175 行）：

- `compute_score(...)` 算出一个标量（`verl_utils_reward_score_gsm8k.py:52` 的签名：
  `compute_score(solution_str, ground_truth, method="strict", format_score=0.0, score=1.0)`）；
- 第 153 行：

```python
reward_tensor[i, valid_response_length - 1] = reward
```

**整条回答只有最后一个有效 token 拿到分数，其余全是 0**。这就是 Day 21 的 outcome
supervision：`advantage` 一会儿会被广播到所有 token，但 reward 本身是稀疏的。

这两个参数都在 `verl_utils_reward_score_gsm8k.py`（不在 naive.py）：
`extract_solution` 第 20-49 行是 strict/flexible 两种抽取，`compute_score` 第 52-72 行是打分。
`naive.py:130` 调 `compute_score` 时**只传了 4 个参数**（data_source/solution_str/ground_truth/extra_info），
所以 `method` 和 `format_score` 用的是 gsm8k 模块的默认值；要改就得用自定义 reward 函数
（`verl_trainer_config_reward_reward.yaml` 里的 `custom_reward_function.path`，Day 23 会用到）。

## 3. Advantage（15 分钟）

`verl_trainer_ppo_core_algos.py` 第 **267–333** 行，`compute_grpo_outcome_advantage`：

```python
scores = token_level_rewards.sum(dim=-1)          # 每条回答一个标量
id2mean / id2std 按 index 分组                     # 同题一组
scores[i] = (scores[i] - mean) / (std + epsilon)   # 和 Day 21 的公式一致
scores = scores.unsqueeze(-1) * response_mask      # 广播到 token，并乘 mask
```

三个细节：

1. `epsilon=1e-6` 加在 std 上——就是我们昨晚纠结的「全对/全错组」除零问题；
2. `torch.std` 默认**无偏**（ddof=1），我们练习里用的是 `pstdev`（ddof=0），
   G=8 时差 `sqrt(8/7) ≈ 1.07`，被学习率吸收了，但要知道；
3. `norm_adv_by_std_in_grpo=False` 就是 Dr. GRPO 的改法（只减均值不除 std）。

## 4. 超参（10 分钟）

`examples_grpo_trainer_run_qwen3_4b_fsdp.sh`（146 行）的默认值：

| 参数 | 示例值 | 含义 |
|---|---|---|
| `algorithm.adv_estimator` | `grpo` | 走上面那个 advantage 函数 |
| `algorithm.use_kl_in_reward` | `False` | KL 不塞进 reward（Day 21 的 Q4） |
| `actor_rollout_ref.actor.use_kl_loss` | `True` | KL 直接进 loss |
| `actor_rollout_ref.actor.kl_loss_coef` | `0.001` | 论文里的 β |
| `actor_rollout_ref.rollout.n` | `5` | **组大小 G** |
| `data.train_batch_size` | `512` | 每步 512 条 prompt |
| `actor.ppo_mini_batch_size` | `256` | 512×5=2560 条采样，分 10 个 mini-batch |
| `data.max_prompt_length` / `max_response_length` | 1024 / 1024 | 和我们的 `config.py` 对齐 |
| `actor.optim.lr` | `1e-6` | 比 SFT 小 |
| `entropy_coeff` | `0` | 不加熵正则 |

最后去 `verl_trainer_config_ppo_trainer.yaml` 里确认这几个键的默认值，以及
`kl_penalty: kl` 的另一个可选值 `low_var_kl`（Day 21 的 k3）。

## 5. 读完要能回答（写在笔记里）

1. `reward_model.ground_truth` 存的是**抽取后**的答案，为什么这样设计？
2. 一条 1024 token 的回答，reward 落在第几个 token？其余 token 的 reward 是多少？
   这个稀疏性和 advantage 的广播是什么关系？
3. `epsilon` 加在 std 上解决什么问题？`norm_adv_by_std_in_grpo=False` 是什么变体、
   为什么有人这么改？
4. 示例用 `use_kl_in_reward=False` + `use_kl_loss=True`，分别对应论文 Eq (2) 和 Eq (3)
   的哪一半？
5. `rollout.n=5`、`train_batch_size=512`、`ppo_mini_batch_size=256` 是什么关系？
   我们 2×4090 + 1.7B（显存 96GB）要把哪几个改小？

## 对照表（今天填完）

| 论文 | verl 里的名字 | 值 / 位置 |
|---|---|---|
| Eq (3) 组内 advantage | | |
| Eq (3) 的 β | | |
| Eq (4) k3 | | |
| 组大小 G | | |
| outcome reward（最后一个 token） | | |
