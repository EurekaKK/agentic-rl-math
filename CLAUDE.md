# CLAUDE.md

## 项目背景

为大模型算法岗求职（2027 届春招）做准备的学习和项目仓库。总体计划和进度见 [PLAN.md](PLAN.md)，按「Day N」推进，不对应具体日期。

- 用户：信息与通信工程硕士（2027 届），本科网络工程。会 Python 和 PyTorch 的基础用法，没有系统学过深度学习，有一定数学基础。求职方向是 Agent 算法和后训练。2026-10-27 起在外实习，工作日每天约 1 小时、周末每天 2–3 小时做这个项目。
- 主项目：Agentic RL。用 GRPO 训练约 1.5B 的 Qwen 模型，在数学题上学会多轮调用 Python 工具，并和 prompt Agent、SFT、纯推理 RL 对比。
- 和用户交流用中文。

## 协作方式

- **学习阶段（PLAN 的 Day 1–14）**：用户的目标是自己学会。不要直接给出练习的完整答案代码，而是讲解原理、提示思路、review 用户写的代码。只有用户明确要求时才给完整实现。
- **项目阶段（Day 15 起）**：可以直接写工程代码（脚手架、评测、数据处理），但核心逻辑（奖励函数、advantage、loss mask、工具接入）要讲清楚原理。用户需要在面试中能解释每一行。
- **每次任务按 1 小时设计**：Claude 先把脚手架、命令、检查清单准备好，用户的时间花在理解核心逻辑、做决定和看结果上。需要整块时间的任务（开云 GPU、启动和检查训练）放到周末。
- 完成某天的任务后，在 PLAN.md 里勾选对应项；实验结果填到 PLAN.md 末尾的结果表里。
- 学习笔记放在 `notes/dayNN.md`。
- Git：每天的内容在新分支 `dayNN` 上提交，再用 `git merge --no-ff` 合并回 `main`，然后删除分支。只在用户要求时提交。

## 目录结构

```text
PLAN.md          计划与进度
CLAUDE.md        本文件
notes/           每日笔记
learn/           阶段 0–1 的练习代码（micrograd、mini GPT 等）
src/             项目代码：评测、工具沙箱、奖励函数、数据处理
scripts/         训练和评测的启动脚本
configs/         实验配置
```

目录在用到时再创建。

本地 Mac 上有一个 uv 建的 `.venv`（Python 3.12，torch 支持 CPU 和 MPS，另有 numpy、matplotlib、jupyter、transformers），用于不需要 GPU 的练习、单元测试，以及用 0.5B 模型调通逻辑（vLLM 和 verl 在 Mac 上跑不了）。运行：`.venv/bin/python <脚本>`。数据集、模型权重、日志、checkpoint 一律**不放进仓库**：本地的放在被 `.gitignore` 忽略的 `data/`、`checkpoints/`、`results/`，云上的放数据盘。

## 云 GPU

2026-10-27 起不能再连接学校的 A800，改为租云 GPU，按小时计费。平台在 Day 15 选定，选定后在这里补上：平台名、实例规格和价格、SSH 别名、数据盘路径、镜像。

### 原则

- 本地仓库是唯一的代码来源，在本地改，再同步到云实例；结果、日志、图表拉回本地 `results/`（不进 Git）。
- 数据集、模型权重、checkpoint、日志放在云实例的**数据盘**上，关机后保留；不放进仓库。
- **开机就在计费**：开机前写好要跑的命令；长任务放 tmux，脚本结束时自动评测、同步结果、关机；用完立刻关机。
- 先在本地 Mac 上把能做的都做完（代码、单元测试、数据处理、用 0.5B 模型调通逻辑），云上只跑需要 GPU 的部分。能在便宜的卡上做的冒烟测试，就不用 80GB 卡。
- 平台的 token、密码不写进仓库，也不要写进 CLAUDE.md。

### 环境经验（来自阶段 0–1 的 A800，换平台后仍适用）

- 国内网络：Hugging Face 用 `HF_ENDPOINT=https://hf-mirror.com`，ModelScope 也可用；PyPI 用 `https://mirrors.aliyun.com/pypi/simple/`；PyTorch wheel 用 `https://mirrors.aliyun.com/pytorch-wheels/cu128/`（`--find-links` 方式）。镜像只配置在项目环境内。
- 装包用 uv，比 pip 快得多（会并行下载）。
- **torch 一定要写全版本号**，比如 `torch==2.11.0+cu128`。只写 `torch` 时，pip 和 uv 会优先装 PyPI 上更新的默认构建，而不是 `--find-links` 里的 CUDA 版本。
- 安装 vLLM 和 verl 时，以它们要求的 torch 版本为准；能用 verl 官方镜像就用镜像。依赖记录在仓库里。
- 运行脚本统一设置 `HF_ENDPOINT` 和 `PYTHONUNBUFFERED=1`（否则经过 `tee` 的日志会攒一大段才写）。
- 启动前看一眼 `nvidia-smi`；长任务一律放 tmux，日志用 `tee` 写到数据盘。

### 禁止事项

- 不要设置全局 Git 身份；在云实例上用 git 时，只在仓库内设置 `git config --local`。
- 不要把大文件（数据集、checkpoint、日志）放进 Git 仓库。
- 不要在实例上留着空跑的进程或开着的实例。
