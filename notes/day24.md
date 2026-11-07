# Day 24：纯推理 GRPO 上机（A100 80G / 24h 块）

这是项目第一次真正跑 GRPO。结论先放：

```text
GSM8K test（1319）  78.2% → 82.5%   (+4.3)
MATH-500（500）     58.2% → 62.2%   (+4.0)
```

## 会话配置

| 项 | 值 |
|---|---|
| 机器 | A100-SXM4-80GB / 16 核 / 47GB 内存 / 196GB 盘 |
| 时长 | 24 小时（¥8/h，¥192） |
| 模型 | Qwen3-1.7B，全参 + FSDP，1 卡 |
| 数据 | GSM8K train 7473 + MATH train 7436（全量） |
| 关键超参 | n=8、train_batch 32、mini 16、lr 1e-6、kl_loss_coef 0.001、loss_agg_mode=token-mean、max_prompt 640 / max_response 1024 |

## 一、环境：九个坑

| # | 坑 | 修法 |
|---|---|---|
| 1 | `apt install aria2c` 不存在 | 包名是 `aria2` |
| 2 | `uv sync` 卡死在 pypi.org 元数据 | 用 verl 锁定的版本号从阿里云装（torch 2.11.0+cu130、vllm 0.24.0） |
| 3 | tar 打包把 `src/agentic_rl/data` 排除了 | 显式文件清单，别用 `--exclude=data` |
| 4 | 缺 `orjson`、`transfer_queue` | 前者 pip 补；后者是从 GitHub 装的 verl 依赖（v0.9.1 的 main_ppo 硬 import） |
| 5 | 默认 FlashAttention2，没装 | `+actor_rollout_ref.model.override_config.attn_implementation=sdpa` |
| 6 | `tensor_model_parallel_size=2` 但只有 1 卡 | `TP=1` |
| 7 | Ray 在 47GB 内存上 OOM 杀 worker | `RAY_memory_monitor_refresh_ms=0` + batch 64→32 + dataloader workers 0 |
| 8 | ref logprob 317s/步（GPU 空转） | 开 `use_dynamic_bsz` + `ppo_max_token_len_per_gpu=16384` → **19s** |
| 9 | 冒烟存下的 checkpoint 被正式训练当续跑点 | 冒烟用独立目录，正式训练直接写死步数 |

另外记录：模型分片 `model-00002-of-00002.safetensors` 第一次没下全（aria2 只报第一个文件），按 index 逐个核对才补上。

## 二、步时间的演进

| 配置 | step time |
|---|---|
| 默认（micro batch 2，无 dynamic batching） | 461 s |
| 开 dynamic bsz + token 上限 16384 | 118–135 s |
| 稳态（训练全程） | 约 130 s |

400 步实际跑了 **14 小时 03 分**。

## 三、训练曲线（400 步）

- **reward 基本是平的**：40 步窗口 0.298 → 0.325 → 0.324 → 0.305 → 0.310 → 0.305 → 0.347 → 0.317 → 0.318
- **`kl_loss` 一路涨**：0.0005 → 0.054（kl_coef=0.001 太弱）
- 响应长度 458 → 513，截断率 0.08–0.16
- `grad_norm` 0.17–0.29，无 NaN

**这里有个重要教训**：训练 reward 平不代表没学到。训练时 rollout 用 verl 默认的 **temperature=1.0**（我们评测用 0.7/0.8），采样噪声把 reward 压得很低；greedy 评测反而涨了 4 个点。**判断有没有学会，要看 greedy 评测，不要看训练 reward。**

## 四、评测（sweep）

verl 存的是 FSDP 分片（`actor/` + `data.pt`，21GB），要先合并：

```bash
python -m verl.model_merger merge --backend fsdp \
  --local_dir <ckpt>/actor --target_dir <hf_dir>   # 注意是 actor 子目录
```

| checkpoint | GSM8K 前 200 | GSM8K 全量 | MATH-500 |
|---|---|---|---|
| base | 78.5% | 78.2% | 58.2% |
| step 150 | **83.5%** | 81.1% | 61.4% |
| step 400 | 79.0% | **82.5%** | **62.2%** |

**两个口径互相矛盾**：200 题子集说 step150 最好，全量说 step400 最好。原因是 200 题子集（GSM8K test 的前 200 条）难度分布和整体不同，小样本评测不可靠——**报数只用全量**。

## 五、收尾还得到什么

- **拒绝采样数据**：800 道 GSM8K × 4 条，保留 1429 条（1.79 条/题），存 `results/day24_grpo/sft_gsm8k.jsonl`，Day 27 的 LoRA SFT 直接用；
- **续跑实验**：从 step400 续到 500，验证“全量口径下更长是否还涨”（进行中）。

## 六、下一次要改的

1. `kl_loss_coef` 0.001 → 0.01（这次 KL 一路涨到 0.054，约束太弱）；
2. 训练采样 `temperature` 显式设 0.7、`top_p` 0.8，和评测一致；
3. `train_batch_size` 提到 64（显存 50GB/80GB 还有余量）；
4. 评测子集不要用于报数，只用于快速排查。

## 结论

GRPO 在 1.7B 上确实有效：两个数据集各涨 4 个点，而且是在 1.7B 这种小模型上。
更大的收获是踩清了 verl 在单卡、48GB 内存、国内网络下的完整配置——这套配置下次开机直接能用。
