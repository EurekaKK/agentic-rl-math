# 租 GPU 跑剩余实验：Runbook

> Colab 已于 2026-12-03 停用（原因见 `scripts/colab/README.md`）。所有剩余实验都在按小时计费的机器上做。
> 本文件是**可照着贴的清单**：每个实验一段命令、预计时长、产物、判据。

## 0. 机器怎么选

| 用途 | 规格 | 单价参考 | 说明 |
|---|---|---|---|
| **E-cost 系列 / 评测 / 小实验** | **1×48G**（4090 / A6000 / A40） | ¥2.2–2.5/卡时 | 1.7B 的 GRPO 够用（G4 97G 只要 143 s/步，48G 估 150–180 s/步） |
| **纯推理 GRPO 500 步重测** | **1×80G**（A100/A800） | ¥8/时 | 24G/48G 上要 30h+，不划算 |
| 4B LoRA 复现（可选） | 1×80G 或 2×48G | — | 优先级最低 |

**硬性要求**：内存 ≥32GB（48GB 最稳；低于 32GB 会在 ref logprob 阶段被 OOM killer 杀）、
数据盘 ≥150GB、驱动支持 **CUDA 13**（`nvidia-smi` 右上角）、Python 3.10–3.12。

## 0.5 开机流程（2026-12-04 实测后修正）

**先开无卡模式装环境，再切 GPU 训练。** 网络下载占了上机时间的大头，放 GPU 上跑等于按 GPU 价买带宽。

```bash
# ① 无卡模式（CPU，约 ¥0.1/时）里一条命令把环境+数据全做完
tmux new -d -s prep 'ROOT=/root/autodl-tmp bash scripts/cloud/prep_cpu.sh > /root/autodl-tmp/logs/prep.log 2>&1'
#    等 /root/autodl-tmp/logs/PREP_DONE 出现：
#    torch 2.11.0+cu130 + torchvision 0.26.0 + vllm 0.24 + verl 0.9.1 + 数据全就绪
#    自检 6 个 import：torch / torchvision / vllm / transformers / verl.trainer.main_ppo / agentic_rl

# ② 切 GPU 模式（容器重启，数据盘保留）→ **立刻在控制台设「定时关机 = 2 小时」**
#    平台侧定时器是唯一可靠的兜底：本地长驻进程会被无声 SIGKILL（12-03 夜实测）

# ③ 自检 GPU 可见，再起训练
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
/root/autodl-tmp/venv/bin/python -c "import torch;print(torch.__version__, torch.cuda.is_available())"
tmux new -d -s auto 'ROOT=/root/autodl-tmp bash scripts/cloud/auto_ecost.sh > /root/autodl-tmp/logs/auto_runner.log 2>&1'
```

### 三个已知坑（脚本里已处理，手工操作时要记得）

| 坑 | 症状 | 处理 |
|---|---|---|
| uv 把 torch 升级 | `import vllm` 直接崩 | 收尾 `pip install --no-deps --force-reinstall` 本地 torch wheel |
| torchvision 版本不配 | `operator torchvision::nms does not exist` → transformers 崩 | torch 2.11 要 torchvision **0.26.0**（阿里云 cu130 没有，从 download.pytorch.org 取） |
| rsync `--exclude data` | `ModuleNotFoundError: agentic_rl.data` | 用锚定写法 `--exclude=/data` |

## 1. 开机后 10 分钟（每次都做）

```bash
# ① 网络体检（3 分钟，不达标就别浪费 GPU 时间）
bash scripts/cloud/netcheck.sh
#    不达标：
#      PyPI 慢 → INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
#      GitHub 不通 → 本地 curl -sL -o verl.tgz https://codeload.github.com/volcengine/verl/tar.gz/refs/tags/v0.9.1
#                    scp verl.tgz <实例>:/root/  →  VERL_TGZ=/root/verl.tgz bash scripts/cloud/setup.sh

# ② 同步代码（本地仓库是唯一来源）
bash scripts/cloud/sync.sh                     # 或 rsync -a --exclude data/ --exclude .venv ./ <实例>:/root/agentic_rl/

# ③ 装环境（幂等，第二次开机基本秒过）
bash scripts/cloud/setup.sh

# ④ 自检
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch, vllm, verl; print(torch.__version__, torch.cuda.is_available(), vllm.__version__)"
free -g | head -2
```

## 2. 实验清单（按价值/成本排序）

### E1. E-cost：让调用本身带成本（**最优先**）

**问题**：三档「按家族罚错」的惩罚（0.05/0.20/1.00）都没能让 `easy` 的调用率下降。
改让每次执行扣 `δ`，模型要权衡"这次调用值不值 δ"。

```bash
# δ=0.3，20 步，从 E8 权重续训
RUN=grpo_tool_ecost STEPS=20 CALL_COST=0.3 \
  INIT_MODEL=/root/data/models/e8_step100 \
  bash scripts/cloud/run_ecost.sh
```

| 项 | 值 |
|---|---|
| 时长 | 训练 20 步 × ~160 s ≈ 55 分钟；合并 2 分钟；两格评测 25 分钟 |
| 产物 | `/root/checkpoints/grpo_tool_ecost/`、合并后 HF、`results/grpo_tool_ecost/*.jsonl` |
| **判据** | `easy` 调用率 **<0.6**、`big_mul/long_sum/mod_pow` ≥0.9、musttool ≥97%、GSM8K ≥68% |

**δ 扫描**（如果 0.3 有效果但没到判据）：再跑 δ=0.6 一组，看调用率是否单调下降。

### E2. C 的 MATH-500 补格（最便宜）

```bash
bash scripts/cloud/eval_only.sh math500 /root/data/models/c_step20
```

| 项 | 值 |
|---|---|
| 时长 | 15 分钟 |
| 用途 | 补上结果表里唯一的空格（C 的 MATH） |

### E3. 两种口径统一：重跑两个 baseline（最贵，价值中等）

**问题**：`纯推理 GRPO`（83.2%）和 `LoRA SFT`（79.3%）的权重丢了，且是 tok1024 口径；
而带工具那三组是 tok2048。结果表混着两种口径。

```bash
# ① 纯推理 GRPO 500 步（80G 卡，约 18h）
bash scripts/cloud/train.sh                    # 现成的纯推理脚本
bash scripts/cloud/eval_sweep.sh               # 合并 + 按 tok2048 评测

# ② LoRA SFT（要先重新采样训练数据，因为 sft_train.parquet 没归档）
python scripts/build_sft_data.py --data /root/data/processed/gsm8k_train.parquet \
  --model /root/data/models/Qwen3-1.7B --n 4 --temperature 0.9 \
  --limit 2000 --out /root/results/sft_gsm8k.jsonl
#     MATH 同理（--limit 1500）
python scripts/build_sft_parquet.py --inputs /root/results/sft_*.jsonl --out /root/data/processed/sft_train.parquet
bash configs/sft_lora_qwen3_1_7b.sh
```

| 项 | 值 |
|---|---|
| 时长 | 18h（纯推理）+ 采样 2h + SFT 1h + 评测 1h ≈ **22h** |
| 花费 | 80G 上约 ¥180 |
| 决策点 | **只有在你打算把结果表印在简历/README 上、并准备回答"能直接比吗"时，才值得做** |

### E4. 训练种子方差（可选，便宜）

```bash
RUN=grpo_tool_ecost_seed2 STEPS=20 CALL_COST=0.3 SEED=2 bash scripts/cloud/run_ecost.sh
```

| 项 | 值 |
|---|---|
| 时长 | 1.5 小时 |
| 用途 | 现在每个配置只有 1 个 seed。评测方差 0.39 已测，训练方差未知 |

### E5. 消融（可选，按需）

| 消融 | 命令改动 | 时长 |
|---|---|---|
| `max_assistant_turns` 2 vs 4 | `MAX_TURNS=2` | 各 1h |
| GRPO 组大小 n=4 vs 8 | `ROLLOUT_N=4` | 各 1h |
| KL 系数 0.001 vs 0.01 | `KL_COEF=0.001` | 各 1h |

### 不做

- **4B 复现**：¥100+，且不改变结论（工具税来自接口，与规模关系未知但可写进 future work）
- **E3/E4/E5 遗留诊断**：边际收益已很低

## 3. 每台机器结束前

```bash
# 产物拉回本地（权重 + 明细 + 日志）
bash scripts/cloud/pull.sh
# 确认本地有：results/<run>/hf/global_step_N/model.safetensors、*.jsonl、logs/
# 然后关机（按小时计费的机器不要空转）
```
