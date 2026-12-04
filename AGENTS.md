# AGENTS.md

## 项目背景

为大模型算法岗求职（2027 届春招）做准备的学习和项目仓库。总体计划和进度见 [PLAN.md](PLAN.md)，按「Day N」推进，不对应具体日期。

- 用户：信息与通信工程硕士（2027 届），本科网络工程。会 Python 和 PyTorch 的基础用法，没有系统学过深度学习，有一定数学基础。求职方向是 Agent 算法和后训练。2026-10-27 起在外实习，工作日每天约 1 小时、周末每天 2–3 小时做这个项目。
- 主项目：Agentic RL。用 GRPO 训练约 1.7B 的 Qwen3 模型，在数学题上学会多轮调用 Python 工具，并和 prompt Agent、SFT、纯推理 RL 对比。
- 和用户交流用中文。

## 协作方式

- **学习阶段（PLAN 的 Day 1–14）**：用户的目标是自己学会。不要直接给出练习的完整答案代码，而是讲解原理、提示思路、review 用户写的代码。只有用户明确要求时才给完整实现。
- **项目阶段（Day 15 起）**：可以直接写工程代码（脚手架、评测、数据处理），但核心逻辑（奖励函数、advantage、loss mask、工具接入）要讲清楚原理。用户需要在面试中能解释每一行。
- **每次任务按 1 小时设计**：OpenCode 先把脚手架、命令、检查清单准备好，用户的时间花在理解核心逻辑、做决定和看结果上。需要整块时间的任务（开云 GPU、启动和检查训练）放到周末。
- 完成某天的任务后，在 PLAN.md 里勾选对应项；实验结果填到 PLAN.md 末尾的结果表里。
- 学习笔记放在 `notes/dayNN.md`。
- Git：每天的内容在新分支 `dayNN` 上提交，再用 `git merge --no-ff` 合并回 `main`，然后删除分支。只在用户要求时提交。
- 本项目使用 OpenCode V2：项目说明只维护 `AGENTS.md`，不要再创建 `CLAUDE.md`。
- 改完代码后运行 `.venv/bin/python -m pytest`，确认没有新增失败；有 skip 时在回复里说明原因。

## 目录结构

```text
PLAN.md          计划与进度
AGENTS.md        本文件（OpenCode 的项目说明）
pyproject.toml   项目包配置、pytest 配置
notes/           每日笔记
learn/           阶段 0–1 的练习代码（micrograd、mini GPT 等）
src/             项目代码：评测、工具沙箱、奖励函数、数据处理
tests/           单元测试（pytest）
scripts/         训练和评测的启动脚本
configs/         实验配置
```

目录在用到时再创建。

本地 Mac 上有一个 uv 建的 `.venv`（Python 3.12，torch 支持 CPU 和 MPS，另有 numpy、matplotlib、jupyter、transformers），用于不需要 GPU 的练习、单元测试，以及用 0.5B 模型调通逻辑（vLLM 和 verl 在 Mac 上跑不了）。运行：`.venv/bin/python <脚本>`。数据集、模型权重、日志、checkpoint 一律**不放进仓库**：本地的放在被 `.gitignore` 忽略的 `data/`、`checkpoints/`、`results/`，云上的放数据盘。

## 云 GPU

2026-10-27 起不能再连接学校的 A800，改为租云 GPU，按小时计费。Day 15 选定：

- **平台**：智星云（主）+ 共绩算力（备）；AutoDL 2026-10 全 GPU 无货，账号保留但不作为主平台
- **主方案**：**2×4090 48G 同机实例**，总显存 96GB；智星云 ¥2.53/卡时 × 2 = ¥5.06/时，共绩 ¥3.02/卡时 × 2 = ¥6.04/时
- **更稳的 48G 替代**：2×A6000 48G ¥4.80/时、2×A40 48G ¥4.40/时；算力略低，1.7B 够用，数据卡比魔改 4090 稳
- **并行**：训练用 FSDP=2（参数/梯度/优化器状态切分），rollout 用 vLLM TP=2，`gpu_memory_utilization≈0.4`，开梯度检查点
- **单卡备选**：A100 80GB ¥8.0/时（智星云）、A800 80GB ¥8.20/时（共绩）；单张 48G 需 `param_offload`/`optimizer_offload`
- **存储**：云主机数据盘；本地盘无冗余，checkpoint/结果要备份到共享存储或拉回本地；保存镜像一般只含系统盘。智星云云主机可扩数据盘并自动挂到 `/data`；没有独立数据盘时，根盘 196GB 够用，但 checkpoint 必须备份
- **内存**：智星云最高只有 **16 核 / 48GB**（8核16G、8核24G、16核32G、16核48G），没有 64GB 档。verl 示例要 64GB 是因为它跑 8 卡、batch 512；单卡 1.7B 用 16核/48G，冒烟时看 RSS，必要时 batch 64→32、dataloader workers 8→2。8核/16G 只够推理、评测和小测试
- **镜像**：优先用平台自带的 PyTorch 镜像，再按 **`nvidia-smi` 报的 CUDA 版本**选 torch：
  - 驱动支持的 CUDA **≥ 13**（AutoDL 常见的 13.0 / 13.2 镜像都在这一类）→ `torch==2.11.0+cu130`。
    这套组合已在 Colab 上全流程验证（训练 + 评测都跑通），阿里云镜像站有
    `pytorch-wheels/cu130/torch-2.11.0+cu130-cp312-*`。
  - 驱动只能到 **12.x**（例如智星云老实例的 550 驱动）→ `TORCH_VER=<对应版本> TORCH_CUDA=cu124`，
    `scripts/cloud/setup.sh` 会拦下来并提示。
  - **别装 cu132 的 torch**：没有验证过，且 vllm 0.24 是配 cu130 测的。
- **Python**：verl 0.9.1 要求 **< 3.13**。镜像自带 3.13 时用 `uv venv --python 3.12` 建独立环境
  （`setup_colab.sh` 已这么做）。
- **上机第一件事**：`bash scripts/cloud/netcheck.sh`（3 分钟量化 PyPI / ModelScope / GitHub 速度，
  达不到 5 MB/s 就先解决网络再开 GPU）。AutoDL 可先开**无卡模式**装环境，再切 GPU 实例。
  GitHub 不通时用 `VERL_TGZ=/root/verl.tgz bash scripts/cloud/setup.sh`（本地下 3 MB 的 tarball 传上去）。
- **预算**：墙钟 50 小时 = 100 卡时，约 ¥240–330（含存储），上限 ¥450；多卡效率按实际 step time 重算
- **Colab 已停用（2026-12-03）**：实例寿命 1–2 小时（API）或闲置 90 分钟（浏览器），而训练要 1.5–3 小时，
  C 与 E-cost 一共白跑 4 次；API 实例写不了 Drive；Colab MCP 的登录还会因 `tools/list` 免鉴权而卡死。
  MCP 配置、凭据、automation 全部删除，`scripts/colab/` 只作历史记录，**不要再用**。
  **剩余实验一律在按小时计费的 GPU 上做**（`scripts/cloud/`），开机前先跑 `scripts/cloud/netcheck.sh`。

### 租机（AutoDL，2026-12-04 起）

- **先在无卡模式（¥0.1/时）把环境装完再切 GPU**：`scripts/cloud/prep_cpu.sh` 一次做完
  venv + torch + torchvision + vllm + verl + 数据，自检 6 个 `import` 全过之后才切。
  网络下载占了上机时间的大头，放 GPU 上跑等于按 GPU 价买带宽（12-03 夜就这么烧了 ¥26）。
- **装依赖用 uv，但最后必须把 torch 钉回去**：uv 解析依赖会把 `torch` 升到最新（实测 2.15.0+cu132），
  而 vllm 0.24 的二进制是对着 `torch==2.11.0` 编的，会直接崩。
  收尾固定动作：`pip install --no-deps --force-reinstall <本地 torch-2.11.0+cu130 wheel>` + 逐个 import 验证。
- **torchvision 必须和 torch 配对**：`torch 2.11 ↔ torchvision 0.26.0`（0.27 是配 2.12 的）。
  版本不对时 transformers 会崩在 `operator torchvision::nms does not exist`。
  阿里云 `pytorch-wheels/cu130/` 没有 0.26，从 `download.pytorch.org/whl/cu130/` 取。
- **rsync 同步代码时排除数据要锚定**：`--exclude=/data`，写成 `--exclude data` 会连
  `src/agentic_rl/data` 一起排除，随后报 `ModuleNotFoundError: agentic_rl.data`。
- **SSH 用对了 key**：本机 `~/.ssh/config` 可能给 `*.seetacloud.com` 指定了别的身份，
  统一写成 `ssh -i ~/.ssh/id_ed25519 -o IdentitiesOnly=yes -p <port> root@<host>`。
- **关机兜底交给平台**：控制台「设置定时关机」是唯一可靠的（本地长驻进程会被无声 SIGKILL，
  12-03 夜守卫在 01:22 消失且无任何日志：不是睡眠、不是重启、不是 jetsam、无崩溃报告）。
  本地脚本（`scripts/cloud/click_poweroff.sh`）只做「尽力而为」：先点控制台按钮，失败再退回 SSH。
- **多卡注意**：4090 无 NVLink，FSDP/TP 走 PCIe；记录 `nvidia-smi topo -m`、NCCL 带宽、1 卡/2 卡 step time；FSDP 分片 checkpoint 评测前要合并成 HF 格式
- **SSH 别名**：`zhixing-2x4090` / `gongji-2x4090`（创建实例后补 host/port）；当前检查实例是 `zhixing-a800`（A100 80G，15GB RAM，只做评测/小测试）

### 原则

- 本地仓库是唯一的代码来源，在本地改，再同步到云实例；结果、日志、图表拉回本地 `results/`（不进 Git）。
- 数据集、模型权重、checkpoint、日志放在云实例的**数据盘**上，关机后保留；不放进仓库。
- **开机就在计费**：开机前写好要跑的命令；长任务放 tmux，脚本结束时自动评测、同步结果、关机；用完立刻关机。
- 先在本地 Mac 上把能做的都做完（代码、单元测试、数据处理、用 0.5B 模型调通逻辑），云上只跑需要 GPU 的部分。能在便宜的卡上做的冒烟测试，就不用 80GB 卡。
- 平台的 token、密码不写进仓库，也不要写进 AGENTS.md。
- **一份数据/接口只保留一个来源**：工具 schema、system prompt 这类会被训练和评测两侧同时使用的东西，
  定义在一个地方（例如 `tools/python_tool.py:PYTHON_TOOL_SCHEMA`），另一侧引用它，并加测试防漂移。

### 环境经验（来自阶段 0–1 的 A800，换平台后仍适用）

- 国内网络：Hugging Face 用 `HF_ENDPOINT=https://hf-mirror.com`，ModelScope 也可用；PyPI 用 `https://mirrors.aliyun.com/pypi/simple/`；PyTorch wheel 用 `https://mirrors.aliyun.com/pytorch-wheels/cu128/`（`--find-links` 方式）。镜像只配置在项目环境内。
- 装包用 uv，比 pip 快得多（会并行下载）。
- **torch 一定要写全版本号**，比如 `torch==2.11.0+cu128`。只写 `torch` 时，pip 和 uv 会优先装 PyPI 上更新的默认构建，而不是 `--find-links` 里的 CUDA 版本。
- 安装 vLLM 和 verl 时，以它们要求的 torch 版本为准；能用 verl 官方镜像就用镜像。依赖记录在仓库里。
- 运行脚本统一设置 `HF_ENDPOINT` 和 `PYTHONUNBUFFERED=1`（否则经过 `tee` 的日志会攒一大段才写）。
- **评测启动必须带 `PATH=/content/venv/bin:$PATH`**：vLLM→flashinfer 的采样 kernel 走 JIT，会 `subprocess` 调 `ninja`；venv 里装了 ninja 但不在 PATH 就会 `Engine core initialization failed`（2026-11-29 白等 1 小时）。同理 `nvcc` 在 `/usr/local/cuda/bin`。
- **`eval_react.py` 是边跑边写 jsonl 的**，用「文件存在」判断评测完成会把半截文件当结果（实测 MATH-500 拉到 24/500 就出了汇总）。判断完成要看日志里的 `acc=` 或行数等于数据集大小。
- 启动前看一眼 `nvidia-smi`；长任务一律放 tmux，日志用 `tee` 写到数据盘。

### verl v0.9.1 单卡（A100 80G / 47GB 内存）实测配置（2026-11-07）

- 装法：torch 2.11.0+cu130 + vllm 0.24.0 从阿里云镜像装；verl 用 `--no-deps -e` 装，
  再补 `orjson`、`transfer_queue`（后者从 `github.com/Ascend/TransferQueue` 装）；
- 必加：`+actor_rollout_ref.model.override_config.attn_implementation=sdpa`（默认要 FlashAttention2）、
  `rollout.tensor_model_parallel_size=1`、`actor.use_dynamic_bsz=true`（ref logprob 从 317s 降到 19s）；
- 内存紧：`RAY_memory_monitor_refresh_ms=0`、`dataloader_num_workers=0`、`train_batch_size=32`；
- **resume 跑不了**：加载 21GB 的 FSDP checkpoint（含优化器状态）会超出 47GB 内存被系统杀掉，
  想续跑只能用合并好的 HF 权重重新初始化；
- checkpoint 是 FSDP 分片，评测前要用 `python -m verl.model_merger merge --backend fsdp
  --local_dir <ckpt>/actor --target_dir <hf>` 合并（注意是 `actor` 子目录）；
- LoRA SFT 同理要 `sdpa` 和 `data.ignore_input_ids_mismatch=true`，`torchrun` 要用 venv 里的绝对路径。

### 禁止事项

- 不要设置全局 Git 身份；在云实例上用 git 时，只在仓库内设置 `git config --local`。
- 不要把大文件（数据集、checkpoint、日志）放进 Git 仓库。
- 不要在实例上留着空跑的进程或开着的实例。
