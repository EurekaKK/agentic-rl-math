# CLAUDE.md

## 项目背景

为大模型算法日常实习做准备的学习和项目仓库。总体计划和进度见 [PLAN.md](PLAN.md)，按「Day N」推进，不对应具体日期。

- 用户：信息与通信工程硕士（2027 届），本科网络工程。会 Python 和 PyTorch 的基础用法，没有系统学过深度学习，有一定数学基础。秋招方向是 Agent 开发。
- 主项目：Agentic RL。用 GRPO 训练约 1.5B 的 Qwen 模型，在数学题上学会多轮调用 Python 工具，并和 prompt Agent、SFT、纯推理 RL 对比。
- 和用户交流用中文。

## 协作方式

- **学习阶段（PLAN 的 Day 1–14）**：用户的目标是自己学会。不要直接给出练习的完整答案代码，而是讲解原理、提示思路、review 用户写的代码。只有用户明确要求时才给完整实现。
- **项目阶段（Day 15 起）**：可以直接写工程代码（脚手架、评测、数据处理），但核心逻辑（奖励函数、advantage、loss mask、工具接入）要讲清楚原理。用户需要在面试中能解释每一行。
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

本地 Mac 上有一个 uv 建的 `.venv`（Python 3.12，torch 支持 CPU 和 MPS，另有 numpy、matplotlib、jupyter），用于不需要 GPU 的学习练习（Day 1–6）。运行：`.venv/bin/python <脚本>`。数据集、模型权重、日志、checkpoint 一律**不放进仓库**，放到下面服务器的对应目录。

## A800 服务器

完整手册在本地：`/Users/eureka/Documents/thz服务器/ai-agent-server-manual.md`。以下是本项目需要用到的部分。

### 连接

```bash
ssh THZ
```

本机已配置 SSH 别名，可以免密登录。服务器主机名 `sa`，Ubuntu 22.04，一张 **A800 80GB PCIe**，驱动 580（支持 CUDA 13.0），**系统没有安装 nvcc**，CUDA 由 Python 环境里的 PyTorch 提供；推荐 cu128。80 核 CPU，94GB 内存，磁盘剩余约 300GB（注意 checkpoint 占用）。

**这是多人共用的 Linux 账号**（`zhangke`）。目录 `zq`、`learn` 等属于其他人，不要动。

### 本项目的服务器目录

```text
/home/zhangke/workspace/eureka/repos/llm/           代码（从本地 rsync 过来）
/home/zhangke/experiments/eureka/llm/runs/          每次实验的输出
/home/zhangke/experiments/eureka/llm/logs/          训练日志
/home/zhangke/experiments/eureka/llm/tensorboard/   TensorBoard
/home/zhangke/checkpoints/eureka/llm/               模型权重和 checkpoint
/home/zhangke/artifacts/eureka/llm/                 导出的图表、结果
/home/zhangke/datasets/external/                    下载的公开数据集
```

`eureka` 下其他项目（belief_evidence_orchestration、cooperscene 等）是用户的科研项目，与本项目无关，不要改动。

### 代码同步

本地仓库是唯一的代码来源，在本地改，再同步到服务器：

```bash
rsync -avP --exclude '.git' --exclude '__pycache__' /Users/eureka/codes/llm/ THZ:/home/zhangke/workspace/eureka/repos/llm/
```

结果拉回本地：

```bash
rsync -avP THZ:/home/zhangke/artifacts/eureka/llm/ /Users/eureka/codes/llm/results/
```

### 网络（已实测）

| 目标 | 状态 | 做法 |
|---|---|---|
| huggingface.co | 不通 | 设置 `HF_ENDPOINT=https://hf-mirror.com`；ModelScope 也可用 |
| PyPI 官方源 | 很慢 | 用 `https://mirrors.aliyun.com/pypi/simple/` |
| download.pytorch.org | 2026-10-20 实测能连上（约 5 MB/s），以前不通 | 默认用 `https://mirrors.aliyun.com/pytorch-wheels/cu128/`（`--find-links` 方式） |
| 用 pip 下载大文件 | 很慢（约 0.3 MB/s），同一镜像用 curl 或 uv 下载可达 8–10 MB/s | 装包用服务器上已有的 `/home/zhangke/.local/bin/uv`，它会并行下载 |
| GitHub（git clone） | 正常 | 直接用 |

镜像只配置在项目环境内，**不要改共享账号的全局 pip 配置**。

### Python 环境

用 micromamba 管理（`mamba` 是它的别名，非交互式 ssh 下用全路径 `/home/zhangke/.local/bin/micromamba`）。本项目计划使用两个环境：

- `llm`：阶段 0–2（MiniMind、TRL、vLLM 评测）。
- `llm-verl`：阶段 3，按 verl 文档的版本矩阵单独安装，避免和 `llm` 的依赖冲突。

服务器上已有的 `minimind-learning` 等环境不是本项目创建的，不要修改。

建环境（服务器手册里的 conda `pytorch-cuda` 方式不推荐，PyTorch 已不再更新 conda 包；用 micromamba 建环境，再用 uv 装包）。`llm` 环境已于 Day 7 建好（torch 2.11.0+cu128）：

```bash
mamba create -n llm python=3.10 -c conda-forge -y
mamba run -n llm pip config --site set global.index-url https://mirrors.aliyun.com/pypi/simple/
uv pip install --python /home/zhangke/.micromamba/envs/llm/bin/python \
  --index-url https://mirrors.aliyun.com/pypi/simple/ \
  --find-links https://mirrors.aliyun.com/pytorch-wheels/cu128/ \
  -r requirements-llm.txt
mamba run -n llm python scripts/check_gpu.py
```

- **torch 一定要写全版本号**，比如 `torch==2.11.0+cu128`。阿里云 PyPI 上有版本更新的默认构建，只写 `torch` 时 pip 和 uv 会优先装那个，而不是 `--find-links` 里的 cu128 版本。
- 安装 vLLM 和 verl 时，以它们要求的 torch 版本为准，必要时重装 torch。依赖记录在仓库里：`llm` 环境是 `requirements-llm.txt`。
- `/home/zhangke/.cache/eureka-wheels/` 存了下载好的 torch wheel，重建环境时可以直接用。

### 运行实验

- 启动前先看 `nvidia-smi`，确认没有其他人在用 GPU。
- 长任务一律放 tmux，日志写到 `experiments/eureka/llm/logs/`：

```bash
ssh THZ "tmux new -d -s <run-name> '/home/zhangke/.local/bin/micromamba run -n llm bash scripts/<script>.sh 2>&1 | tee /home/zhangke/experiments/eureka/llm/logs/<run-name>.log'"
ssh THZ "tmux ls"
ssh THZ "tail -n 50 /home/zhangke/experiments/eureka/llm/logs/<run-name>.log"
```

- 运行脚本里统一设置 `HF_ENDPOINT`，并把输出目录指向 `experiments/`、`checkpoints/` 下的对应路径。

### 禁止事项

- 不要设置全局 Git 身份；在服务器上用 git 时，只在仓库内设置 `git config --local`。
- 不要改 NVIDIA 驱动、内核和网络配置（netplan），不要重启服务器。
- 不要把包装进系统 Python，不要用一个全局环境跑所有项目。
- 不要把大文件（数据集、checkpoint、日志）放进 Git 仓库。
