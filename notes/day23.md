# Day 23：数据预处理 + verl reward 函数

全部在本地完成，没有开 GPU。

## 今天做了什么

| 文件 | 作用 |
|---|---|
| `src/agentic_rl/data/math_datasets.py` | GSM8K / MATH-lighteval → verl parquet（`load_*`、`build_records`、`write_parquet`、`to_verl_parquet`） |
| `src/agentic_rl/rewards/format.py` | 格式分：**只看有没有合法的 `\boxed{}`**（和判分同一个解析器） |
| `src/agentic_rl/rewards/verl_reward.py` | verl 的 `compute_score` 适配层：`1.0×答对 + 0.1×格式`，返回 dict |
| `src/agentic_rl/config.py` | `REWARD_CORRECT_WEIGHT=1.0`、`REWARD_FORMAT_WEIGHT=0.1` |
| `scripts/build_verl_data.py` | 一条命令生成 parquet（云端把 `--out-dir` 指到数据盘） |
| `tests/test_verl_data.py` / `test_verl_reward.py` | 12 个测试（字段、去重、超长过滤、无答案丢弃、parquet 回读、歧义） |

```text
111 passed, 1 skipped
```

本地生成的数据（`data/` 被 gitignore）：

```text
gsm8k: data/processed/gsm8k_train.parquet   7473 条   3.2 MB
math:  data/processed/math_train.parquet    7436 条   3.5 MB
```

MATH 少了 64 条：solution 里抽不出 `\boxed{}` 的样本被丢掉了（留着 reward 恒 0）。
两个文件都验过：`extra_info.index` 唯一且等于行号（GRPO 分组的前提）、prompt 是
`system + user`、`reward_model.ground_truth` 和源数据抽出来的一致。

## 三个和数据格式有关的决定

1. **prompt 里放 system 消息**：verl 官方预处理把「按 `####` 收尾」的指令拼在题面后面；
   我们统一用 `COT_SYSTEM_PROMPT`（要求 `\boxed{}`），和 baseline 0、评测用的 prompt
   完全一样。训练/评测分布一致比“跟官方格式”更重要。
2. **ground_truth 用抽取后的答案**：GSM8K 从 `#### 18` 抽 `18`；MATH 从 solution 里
   抽**最后一个** `\boxed{}`。抽取放在数据侧做一次，rollout 侧就不用重复解析。
3. **`extra_info.index` 必须连续且唯一**：GRPO 靠它分组（`core_algos.py:299`）。

## 关于 MATH-lighteval 的一个坑

这个数据集**没有 `answer` 字段**，只有 `problem / level / solution / type`。
ground truth 得从 `solution` 里抽最后一个 boxed——和 Day 17 笔记里“verl 的预处理脚本
不用 answer”对上了。第一次加载时 `row["answer"]` 会直接 KeyError。

另外 `datasets.load_dataset("openai/gsm8k")` 在镜像上走不通（先访问 Hub API，
镜像常被限流），改成直接下载 parquet 再用 pyarrow 读：

```python
url = f"{HF_ENDPOINT}/datasets/{repo}/resolve/main/{path}"
```

这样少一个 `datasets` 依赖，云端也更稳。

## Reward 的设计

```python
score = 1.0 * 答对 + 0.1 * 格式对
返回 {"score": ..., "acc": ..., "format": ..., "ambiguous": ...}
```

- **格式对**：`extract_last_boxed(response) is not None`，和判分同一个解析器，
  不会出现“训练觉得对、评测觉得错”；
- **歧义直接 0**：出现两个不同答案时答对和格式分都不给，否则“多写几个答案”能被奖励；
- **返回 dict**：`naive.py` 会把 `acc`/`format` 写进 `reward_extra_info`，训练日志能分开看
  准确率和格式率，调 0.1 这个权重时有数据可依；
- 权重放 `config.py`：实验记录里能直接写“格式权重 0.1”。

## 三个设计问题的答案（自己答的 + 补充）

1. **格式分为什么只判 `\boxed{}`**：要求就是 boxed，限制到“能抽出答案”足够了；格式分只占
   0.1，是微调信号。补充：规则越细越容易被优化——给“有步骤”加分模型就写废话，给“长度”加分
   就拉长，这些都是 Day 34 要防的 reward hacking。

2. **歧义为什么两个 0**：如果“蒙对”也给分，模型会学会一次输出很多答案来提高命中率，而不是
   提高数学能力。补充：歧义时我们不知道模型“想说的”是哪个答案，判对等于虚高准确率；
   `_is_ambiguous` 的原则是“宁可判错，不奖励蒙对”。

3. **system prompt 为什么放数据里**：加上它才是完整输入，保证和评测/baseline 0 的 prompt
   一致，四组对比才可比。补充：题面里不带 `####` 指令，模型不会看到和训练无关的格式要求。

## prompt 长度实测（Qwen3 tokenizer）

| 数据集 | 中位数 | p99 | 最大 | >512 | >640 |
|---|---|---|---|---|---|
| GSM8K train | 96 | 167 | 252 | 0 | 0 |
| MATH train | 89 | 398 | 627 | 15 | **0** |
| GSM8K test（评测） | 98 | – | 229 | 0 | 0 |
| MATH-500（评测） | 91 | – | 832 | – | 3 |

结论：

- **训练集 `max_prompt_length=640`**，覆盖全部 14909 条，一条都不用丢，也不会截题面；
- **评测不需要截断**：MATH-500 最长 832，832+1024=1856 < `max_model_len=2048`，放得下；
- 之前按 512 估的 13 条超长是 Qwen2.5 tokenizer 的近似值，换 Qwen3 精确算是 15 条，但 640 全
  覆盖——所以不需要在数据侧过滤。

## 还没做的

- 云端还没生成 parquet、也没跑过 verl（Day 24 冒烟）；
- 训练用的 model 路径、`data.train_files` 等配置还没写进启动脚本；
- 训练数据**用全量**（GSM8K 7473 + MATH 7436）：截小数据不会省每步的钱，只会让同一个 epoch
  更短、同一批题被重复更多次，所以不截（Day 23 决定）；
- 训练成本用**总步数**控制：Day 24 冒烟测出 step time 后，按预算倒推 `total_training_steps`；
- 工具版的 prompt/reward（Day 30）复用这套结构，只换 system prompt 和 reward 里的
  “工具调用”项。

## 明天

Day 24 是周末任务：开 2×4090（64GB 内存），装 verl、传 parquet、冒烟几十步，
确认显存和日志正常后启动纯推理 GRPO。

启动配置已经写好：`configs/grpo_reasoning_qwen3_1_7b.sh`，里面固定了今天定下的全部值
（n=8、train_batch=64、mini_batch=32、640/1024、KL 进 loss + low_var_kl、reward 路径），
只留 `STEPS` 等冒烟后按预算填。配置项的准确名字核对过 v0.9.1 的 `_generated_ppo_trainer.yaml`。
