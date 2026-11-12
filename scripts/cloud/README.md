# 云端会话脚本

## Day 31：工具 GRPO 冒烟（2×4090，约 30 分钟）

今天的会话**不训练**，只验证多轮工具链路。三步：

一条命令跑完整个会话（环境 → 冒烟 → baseline 1 → 训练 → 自动评测）：

```bash
bash scripts/cloud/day31_session.sh

# 时间紧：先不重跑 baseline 1
SKIP_BASELINE=1 bash scripts/cloud/day31_session.sh

# 只跑某一步
bash scripts/cloud/day31.sh          # 冒烟
bash scripts/cloud/baseline1.sh      # baseline 1
STEPS=300 bash scripts/cloud/train_tool.sh
bash scripts/cloud/finish_tool.sh    # 训练结束后合并 + 全量评测（会话脚本会自动起）
```

盘保留时 `setup.sh` 会先试 import，torch/vllm/verl 都在就跳过安装（几秒过）。
GPU 数自动取 `min(nvidia-smi -L, 2)`，2 卡自动 FSDP=2 + TP=2；单卡退回 NGPU=1。

| 阶段 | 时间 | 花费（2×4090 ¥5.06/h） |
|---|---|---|
| setup（盘保留） | 1–2 分钟 | ≈ ¥0.1 |
| 冒烟 2 步 + 看轨迹 | 10–15 分钟 | ≈ ¥1 |
| baseline 1 全量 | 约 50 分钟 | ≈ ¥4 |
| 正式训练 300 步 | 9–12 小时 | ¥45–60 |
| 收尾：合并 + 带工具全量评测 | 约 1 小时 | ≈ ¥5 |

训练或评测挂了都**不关机**：块是预付的。崩溃由 `watchdog.sh` 自动 resume（最多 3 次），
NaN 则停下等人；收尾完成后出现 `/root/logs/finish_tool.done`。

```bash
# 本地：同步代码（用 ~/.ssh/config 里的别名）
bash scripts/cloud/sync.sh zhixing-2x4090

# 云上
ssh zhixing-2x4090
cd /root/agentic_rl
bash scripts/cloud/preflight.sh      # 只读检查：GPU/驱动/内存/venv/模型/数据
bash scripts/cloud/setup.sh        # 盘保留的话 1–2 分钟
bash scripts/cloud/day31.sh        # 生成工具 parquet → 2 步冒烟 → 查 mask → 打轨迹

# 冒烟过了再选一个：
bash scripts/cloud/baseline1.sh                      # 重跑 baseline 1 全量，约 50 分钟
STEPS=300 bash configs/grpo_tool_qwen3_1_7b.sh       # 正式训练，放 tmux
```

`day31.sh` 会在这些情况下非 0 退出，**不要跳过**：没有 `[mask-debug]` 输出、日志里出现
`!!!`（工具 token 进了 loss）、`samples with >=1 call: 0`（一次工具都没调）。

`baseline1.sh` 把旧结果改名成 `react_gsm8k_oldprompt.jsonl`，并用 `--max-turns 4` 和训练的
`max_assistant_turns=4` 对齐（Day 20 用的是 3）。

2×4090 的默认参数在 `configs/grpo_tool_qwen3_1_7b.sh` 里由环境变量给：
`NGPU=2`（torchrun 起两进程，FSDP=2）、`TP=2`（vLLM 张量并行）、`ROLLOUT_GPU_MEM=0.4`。

**建实例时先看驱动**：`setup.sh` 装的是 `torch 2.11.0+cu130`，需要驱动支持 CUDA 13（≈580+）。
开机第一屏 `nvidia-smi` 的 `CUDA Version` 小于 13 会直接停下并提示换镜像，不要硬装。
规格选 16 核 / 48GB 内存（智星云最高档），8 核 16G 只够推理。

一次 **16 小时** 的 A100 会话（¥8/h × 16 = ¥128，磁盘 200GB 保留另计 ≈ ¥2.88/天）里，
把 Day 20 的 baseline 和 Day 24 的 GRPO 一次做完。

## 用法

```bash
# 本地：代码同步到实例（tar 或 rsync，仓库里的 data/ checkpoints/ 不传）
tar -czf /tmp/repo.tgz --exclude=.venv --exclude=.git --exclude=data \
    --exclude=checkpoints --exclude=results --exclude=third_party .
scp -P <port> /tmp/repo.tgz root@<host>:/root/
ssh -p <port> root@<host> 'mkdir -p /root/agentic_rl && tar -xzf /root/repo.tgz -C /root/agentic_rl'

# 实例上：一条命令跑完整个会话
bash /root/agentic_rl/scripts/cloud/session.sh
```

`session.sh` 依次调用三个脚本：

| 脚本 | 阶段 | 时间 |
|---|---|---|
| `setup.sh` | 检查 GPU/内存、装工具、venv + vLLM + verl、模型、数据 | 5–40 分钟（盘保留时很快） |
| `baselines.sh` | baseline 0（GSM8K 全量 + MATH-500）、baseline 1（先 20 题验调用率） | 约 50 分钟 |
| `train.sh` | GRPO 冒烟 20 步 → 按实测 step time 算步数 → tmux 正式训练 + 看门狗 | 约 14 小时 |
| `eval_sweep.sh` | 训练结束后自动跑：每个 checkpoint 评 200 题 → `sweep.csv`；最后一个 checkpoint 跑全量 | 约 40 分钟 |

## 时间表（16h）

```text
0:00–0:10  环境检查（数据盘保留的话，venv/模型/数据都在，只要验一下）
0:10–0:45  baseline 0
0:45–1:10  baseline 1（20 题验调用率；为 0 会主动停，不烧全量）
1:10–1:50  GRPO 冒烟 20 步，测 step time
1:50–15:00 正式训练，步数 = (HOURS×60 − 45) / step_time
15:00–15:40 自动 sweep：每个 checkpoint 在 GSM8K 前 200 题上评一次
15:40–16:00 最后一个 checkpoint 跑全量 GSM8K + MATH-500
```

收尾作业在 tmux `finish` 里等训练结束（`while tmux has-session -t grpo`），断线也会执行；
跑完会 touch `/root/logs/finish.done`。

## 三个重要约定

1. **脚本里没有 shutdown**：实例按时长预付，关机不退钱，关机也省不了。块到期平台会自动释放。
2. **崩了不关机、续跑**：训练在 tmux 里，看门狗每 60 秒检查，进程挂了用 `resume_mode=auto`
   从最近的 checkpoint 接着跑，最多 3 次；出现 NaN 就停下等人。
3. **磁盘保留、结果不丢**：`save_freq=50`、`max_actor_ckpt_to_keep=2`，盘上始终只有最近两个
   checkpoint（约 7GB）；结果 jsonl 很小，本地每次拉走。

## 本地要做的

- 训练启动后：每隔一段时间 `scp` 拉 `/root/results/*.jsonl`；
- 训练结束后：拉 `/root/results/sweep.csv`（准确率 vs 步数）、`final_gsm8k.jsonl`、`final_math.jsonl`；
- 会话结束后：确认 `/root/checkpoints/grpo_reasoning/` 下有 `global_step_*` 和 `latest_ckpt`，
  下次开机 `resume_mode=auto` 会自己找到它；
- 结果写进 `PLAN.md` 的结果表。

## 内存规格

智星云 CPU/内存只有 8核16G、8核24G、16核32G、**16核48G** 四档，没有 64GB。
verl 示例的 64GB 是 8 卡 + batch 512 的场景；我们单卡 1.7B + batch 64 先试 16核/48G，
冒烟时看 `free -g` 和进程 RSS，OOM 就把 `TRAIN_BS` 降到 32（`train.sh` 会自动重试一次）。

## 其他实验（SFT / 工具 GRPO）

`session.sh` 只覆盖「baseline 0/1 + 纯推理 GRPO」。另外两个实验的完整命令见
`configs/README.md`，这里只记要点：

```bash
# baseline 3：LoRA SFT（约 45 分钟）
python scripts/build_sft_data.py --data /root/data/processed/gsm8k_train.parquet \
    --model /root/data/models/Qwen3-1.7B --n 4 --limit 2000 --out /root/results/sft_gsm8k_2000.jsonl
python scripts/build_sft_parquet.py --inputs /root/results/sft_gsm8k_2000.jsonl \
    --out /root/data/processed/sft_train.parquet
bash configs/sft_lora_qwen3_1_7b.sh

# 主方法：工具 GRPO（先冒烟 2 步看轨迹和 mask）
python scripts/build_tool_data.py --dataset all --out-dir /root/data/processed
STEPS=2 bash configs/grpo_tool_qwen3_1_7b.sh 2>&1 | tee /root/logs/tool_smoke.log
```

工具脚本自带 `PYTHONPATH=/root/agentic_rl/src`（工具类的 `class_name` 靠它 import）。

## Day 31 会话建议（待执行）

```text
0:00–0:10  环境检查（盘保留的话 venv/模型/数据都在）
0:10–0:20  生成工具版 parquet：scripts/build_tool_data.py --dataset all
0:20–0:30  baseline 1 重跑准备：确认 prompts.py 是无状态版（旧 56.0% 作废）
0:30–1:30  baseline 1 全量重跑（1319 题，约 50 分钟）
1:30–2:00  工具 GRPO 冒烟 2 步：人工看 rollout 轨迹（工具调用、observation、mask）
2:00–...   冒烟通过 → 正式训练（步数按 step time 和剩余时长倒推）
```

## 还没在真机验证过的地方

- `setup.sh` 用 verl 的 `uv sync --extra vllm --extra fsdp`（锁文件决定 torch 2.11 + vLLM 0.24），
  我们的评测代码和训练共用一个 venv；如果 `uv sync` 在真机上失败，再退回手工装；
- `custom_reward_function.path` 在 v0.9.1 是**顶层键**（不是 `reward.` 下面），
  已按 `_generated_ppo_trainer.yaml` 核对；
- `+data.apply_chat_template_kwargs.enable_thinking=false` 是否被 rollout 侧沿用
  （如果日志里出现 `<think>`，说明只作用在数据集侧，需要在 rollout 配置里再传一次）。
