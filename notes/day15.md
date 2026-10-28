# Day 15：阶段 2 开工——代码结构、基座模型、云平台

## 今天的目标

阶段 0–1 是“学会”，阶段 2 开始是“做出来”。今天不跑训练，只做三件事：

1. 把项目代码结构搭起来，后面 Day 16–37 的代码都有地方放；
2. 选定基座模型（已确认 **Qwen3-1.7B**）；
3. 选定云 GPU 平台并估算总预算（已确认 **2×4090 48G，智星云主用、共绩备用**；AutoDL 全无货）。

今天结束时，你应该能回答：为什么选这个模型、为什么选这个平台、钱大概花在哪。

## 已经准备好的（不用你做）

- 新分支 `day15`。
- 项目骨架：`src/agentic_rl/`、`tests/`、`configs/`、`pyproject.toml`。
- 本地测试环境装了 pytest，现在跑：

  ```bash
  .venv/bin/python -m pytest
  # 3 passed, 25 skipped
  ```

  3 个通过的是评测统计；25 个 skip 的是 Day 16/18 才实现的答案判分和沙箱测试。测试先写出来，是为了把“什么叫正确”先定义清楚。
- 调研结果和预算表都写在下面。

## 今天你要做的（约 1 小时）

| 时间 | 事情 |
|---|---|
| 15 分钟 | 看下面的项目结构，知道每个文件对应哪一天 |
| 10 分钟 | 看基座模型对比，确认“非思考模式”这个实验设计 |
| 10 分钟 | 看云平台对比和预算表，确认 ¥450 的上限 |
| 15 分钟 | 注册智星云、共绩，查看 **2×4090 48G** 实时库存；**今天不要开 GPU 实例** |
| 10 分钟 | 把“今天卡住的地方”和“明天要补的”补上 |

---

## 决策 1：基座模型选 Qwen3-1.7B

### 对比

| 模型 | 参数量 | 非思考 MATH-500 | BFCL v3（工具调用） | 上下文 | verl 支持 | 结论 |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | 1.5B | 55.0 | 47.8 | 32K | 很成熟 | 保守备选 |
| **Qwen3-1.7B** | **1.7B** | **73.0** | **52.2** | **32K** | **官方 GSM8K 示例** | **选它** |
| Qwen3.5-2B | 2B | 更强，但多模态 | – | 256K | verl 支持不成熟 | 不选 |

数字来自 Qwen3 技术报告 Table 20（非思考模式）。Qwen3.5-2B 是 2026 年 3 月的小模型，能力更强，但它是**原生多模态**模型，vLLM 要 main 分支，verl 直到 2026 年 6 月还有 “Qwen3.5 is not supported” 的 issue（#6725、#6563）。这个项目的价值在 Agentic RL 的方法和对比，不在追最新模型；把时间花在环境适配上不划算。

### 为什么是 Qwen3-1.7B

1. **verl 官方示例就是它**：Qwen 文档里的 verl GRPO 示例用 Qwen3-1.7B，单张 80GB 卡，`max_response_length=1024`，我们可以直接复用这套配置，少踩坑。
2. **数学和工具调用都明显更强**：非思考模式 MATH-500 73.0（Qwen2.5-1.5B 是 55.0），BFCL v3 52.2（47.8）。对多轮工具调用来说，模型先要“愿意调用、调得对”，起点高很多。
3. **非思考模式可控**：Qwen3 是混合思考模型，可以显式 `enable_thinking=False`，行为接近 Qwen2.5-Instruct。主实验统一关掉 thinking，回答长度可控，和 CoT baseline 也可比。
4. **单卡放得下**：1.7B 总参数（非 embedding 1.4B），28 层，16 个 Q head / 8 个 KV head，32K 上下文，词表 151,669。全参 GRPO 的 policy 约 27GB（16 字节/参数）、ref 约 3.4GB，加 vLLM 和激活，80GB 够用。
5. **Apache 2.0**，商用和修改都没问题。

### 思考模式：主实验关闭

主实验统一用 **非思考模式 + 显式 CoT prompt**，`max_response_tokens=1024`。

原因：

- Qwen3 的 chat template **默认开启 thinking**。如果不显式传 `enable_thinking=False`，评测和 verl rollout 都会生成 `<think>...</think>`，长度可能直接吃满 1024 token，训练和评测的成本、方差都会变大。
- 多轮工具调用时，每一轮都 think，轨迹长度会翻几倍；1.7B 级的模型 thinking 质量也不稳定。
- 关掉 thinking 后，和 Qwen2.5 风格的 CoT 基线更可比，四组对比更干净。

后面如果预算有余，可以把“thinking on”作为一个消融，但**不放进主线**。这是一个可以在面试里讲的取舍：为了控制 rollout 成本和变量，主实验固定非思考模式。

### 备选方案

如果 Day 24 冒烟测试发现 Qwen3-1.7B 在 verl 里有兼容问题（例如 chat template、logprob 对不上），再退回 `Qwen2.5-1.5B-Instruct`。代码里模型 ID 已经放在 `src/agentic_rl/config.py`，改一个环境变量就能切，不需要改业务代码。

---

## 决策 2：云平台改用 2×4090 48G（智星云主 / 共绩备）

### 发生了什么

2026 年 10 月 AutoDL 的 GPU 库存非常紧，A800/H20/H800/4090/5090 全部显示无货，已经注册的账号暂时开不了机。继续等会拖慢整个阶段 2，所以平台改为 **智星云（主）+ 共绩算力（备）**，并用 **2×4090 48G** 做多卡训练；预算按 ¥2.53–3.02/卡时重算。

### 方案对比

价格是 2026 年 10 月官网/公开页面查到的，**下单前以页面实时价格和库存为准**。

| 方案 | 卡型 | 参考价格 | 总显存 | 结论 |
|---|---|---|---|---|
| **智星云 2×4090 48G** | 2×4090 48G | **¥2.53/卡时 × 2 = ¥5.06/时** | **96GB** | **主选**：比单卡 80G 便宜，能练多卡 |
| 智星云 2×A6000/A40 48G | 2×A6000 / A40 48G | ¥2.40×2=¥4.80/时；¥2.20×2=¥4.40/时 | 96GB | 更稳、更便宜；算力略低，1.7B 够用 |
| 共绩 2×4090 48G | 2×4090 48G | ¥3.02/卡时 × 2 = ¥6.04/时 | 96GB | 备选：智星云没货时用 |
| 智星云 1×A100 80G | A100 80G | ¥8.0/时 | 80GB | 单卡更省心；80G 有货且不想折腾多卡时用 |
| 共绩 1×A800 80G | A800 80G | ¥8.20/时 | 80GB | 同上 |
| AutoDL | A800 80G | ¥5.59/时 | 80GB | **当前全无货**，账号保留，不作为主平台 |

### 怎么选

1. **先确认 2×4090 48G 是同一台机器上的 2 卡实例**，不是两个独立的单卡实例。只有同一台机器才能做 FSDP + vLLM TP=2。
2. 智星云有货就用智星云（¥5.06/时）；没有就共绩（¥6.04/时）。如果 2×4090 48G 是魔改卡且价格没优势，**2×A6000 48G（¥4.80/时）或 2×A40 48G（¥4.40/时）更稳**，1.7B 够用。
3. 如果两家都没有 2×4090 48G，再退回 1×A100/A800 80G（¥8.0–8.2/时）。
4. 如果只有单张 48G，也能跑，但要开 `param_offload`/`optimizer_offload`，先冒烟测试；24G 只做评测/环境准备，不做全参训练。

### 2×4090 48G 为什么够

FSDP=2 把 policy 的参数、梯度、优化器状态切到两张卡：

| 项目 | 每卡占用 |
|---|---:|
| policy 参数 bf16 | ~1.7GB |
| policy 梯度 bf16 | ~1.7GB |
| fp32 主权重 | ~3.4GB |
| Adam m/v | ~6.8GB |
| ref 模型 | ~1.7GB |
| vLLM 权重 + KV cache（TP=2，`gpu_memory_utilization=0.4`） | ~19GB |
| 激活（梯度检查点后） | ~2–4GB |
| **峰值** | **~38–40GB / 卡** |

48GB 卡还剩 8–10GB 余量。注意：**不能按 DDP 每张卡放全量参数**，否则 27GB policy + 3.4GB ref + vLLM 会超过 48GB；必须让 FSDP 真正切分。

### 多卡会踩的坑（也是这次要练的）

- **拓扑**：`nvidia-smi topo -m` 看两张卡是 PCIe 还是 NVLink。4090 没有 NVLink，FSDP/TP 走 PCIe，通信是瓶颈。
- **NCCL**：`NCCL_DEBUG=INFO` 看走的是 PCIe 还是网络；用 `nccl-tests` 的 `all_reduce_perf` 测实际带宽。
- **FSDP**：参数 all-gather、梯度 reduce-scatter；确认 `fsdp_size=2`，每卡显存均衡，不要一张卡 OOM 另一张空着。
- **vLLM TP=2**：`tensor_model_parallel_size=2`，每层 attention/MLP 都要 all-reduce；`gpu_memory_utilization=0.4` 左右，给训练留空间。
- **混合引擎切换**：actor/ref 在训练和 rollout 之间切换、offload；这里最容易 deadlock 或 OOM。
- **checkpoint**：FSDP 保存的是分片权重，评测前要合并成 HF 格式；保存/合并/加载都要测。
- **扩展效率**：记录 1 卡和 2 卡的 step time；理想 2×，实际 1.3–1.8×；按“每步成本”而不是“每小时价格”判断值不值。
- **稳定性**：48G 4090 是魔改卡，长跑要勤存 checkpoint；监控温度、功耗、PCIe 速率。
- **先跑检查脚本**：Day 20 开机后先跑 `torchrun --nproc_per_node=2 scripts/check_multigpu.py`，确认拓扑和 NCCL 带宽，再上 verl 的 5 步冒烟测试。

### 面试可以怎么讲

- **为什么 2×48G ≠ 96G**：显存是分散的，参数必须切分；4090 没有 NVLink，FSDP/TP 走 PCIe，通信有开销。
- **FSDP vs DDP**：DDP 每张卡一份完整参数，只适合单卡放得下；FSDP 把参数、梯度、优化器状态都切分，省显存但 all-gather/reduce-scatter 更多。
- **FSDP vs TP**：FSDP 切整个模型状态，适合训练；TP 切单层矩阵，适合推理/大层。verl 里 actor 用 FSDP，rollout 用 vLLM TP。
- **扩展效率**：`step_time(1 卡) / step_time(2 卡)`，理想 2×，实际 1.3–1.8×；按“每步成本”而不是“每小时价格”判断。
- **checkpoint**：FSDP 保存的是分片权重，评测前要合并成 HF 格式；保存、合并、加载都要测。

### 预算

按 2×4090 48G（¥2.53/卡时）估算，墙钟 50 小时 = 100 卡时：

| 阶段 | 内容 | 墙钟小时 | 卡时 |
|---|---|---:|---:|
| Day 20 | 云端初始化 + 多卡检查 + baseline 评测 | 3 | 6 |
| Day 24 | 纯推理 GRPO 冒烟测试 | 2 | 4 |
| Day 24–25 | 纯推理 GRPO 正式训练 | 8 | 16 |
| Day 25 | checkpoint 合并 + 评测 | 2 | 4 |
| Day 27 | 拒绝采样（SFT 数据） | 4 | 8 |
| Day 27 | LoRA SFT + 评测 | 3 | 6 |
| Day 31 | 带工具 GRPO 冒烟测试 | 2 | 4 |
| Day 31–33 | 带工具 GRPO 正式训练 | 12 | 24 |
| Day 33 | 四组对比评测 | 3 | 6 |
| Day 34–35 | 消融实验 | 5 | 10 |
| 缓冲 | 重跑、调试、排队 | 6 | 12 |
| **合计** | | **50** | **100** |

- GPU：100 卡时 × ¥2.53 = **¥253**（智星云 2×4090）；共绩约 **¥302**；2×A6000/A40 约 **¥220–240**。
- 存储/镜像：约 ¥20–30。
- **合计约 ¥240–330，上限 ¥450**，比单卡 80G 便宜。
- 如果多卡效率只有 1.5×，同样任务墙钟会变成约 65 小时 = 130 卡时，约 **¥329–393**；仍然在预算内。
- 如果改用 1×A100 80G：50 卡时 × ¥8.0 = **¥400**，加存储约 ¥420–440。

**这些是估算，不是承诺。** Day 24 冒烟测试会测出真实的“每步耗时”和多卡扩展效率，到时候用实际数字重算。

### 省钱纪律

- 能在本地做的（写代码、单元测试、数据处理、0.5B 模型调逻辑）不要上云。
- 云端只做三件事：GPU 评测、GPU 训练、需要大显存/大模型的验证。
- 装环境、下模型尽量在便宜卡或按秒计费的实例上做，装完立刻关；两家都没有 AutoDL 的 ¥0.1 无卡模式，这一步要算进预算。
- 长任务一律 `tmux` + `tee` 日志；脚本最后自动评测、同步结果、关机。
- 共绩的本地盘无冗余，重要 checkpoint/结果要备份到共享存储或拉回本地；智星云保存镜像一般只含系统盘，数据盘要单独备份。
- 每次开机前写好命令清单；不开着实例查资料、写代码。
- 两家都按秒/按小时计费，关机后确认不再收 GPU 费；存储费另算。
- 多卡任务按“卡时”算钱：2 卡跑 1 小时 = 2 卡时，不要只看墙钟。

---

## 项目结构

```text
src/agentic_rl/
  config.py                模型 ID、路径、采样参数、thinking 开关
  prompts.py               CoT / ReAct 的 system prompt（Day 19 定稿）
  rewards/
    answer.py              答案抽取 + 数值/表达式等价（Day 16）
    format.py              格式奖励（Day 23）
    verl_reward.py         verl reward function 适配层（Day 23）
  sandbox/
    python_exec.py         子进程执行、超时、内存限制、输出截断（Day 18）
  eval/
    generate.py            vLLM 批量生成（Day 17，只在云上跑）
    metrics.py             准确率、工具调用次数、轮数统计（已完成）
  agent/
    react.py               ReAct 多轮循环（Day 19）
  data/
    math_datasets.py       GSM8K / MATH -> verl parquet（Day 23）
    sft.py                 拒绝采样 -> SFT 数据（Day 26）
tests/
  test_metrics.py          现在就能跑
  test_answer.py           Day 16 去掉 skip
  test_sandbox.py          Day 18 去掉 skip
scripts/
  check_multigpu.py        Day 20：拓扑 + NCCL all-reduce 带宽检查
```

为什么这样分：

- **`rewards/`、`sandbox/`、`agent/`、`eval/` 分开**：面试时每一块都能单独讲，不会混在一个大脚本里。
- **测试先写、实现后填**：Day 16 的边界情况（多个 `\boxed`、千分位、分数等价）先变成测试，实现时不会漏。
- **`src` 布局 + `pyproject.toml`**：云端 `uv pip install -e .` 就能导入，不需要改 `PYTHONPATH`；本地 pytest 也已经配好 `pythonpath = ["src"]`。

今天不用改这些文件。Day 16 从 `rewards/answer.py` 开始，先写实现，再把 `tests/test_answer.py` 的 skip 删掉。

---

## 平台注册清单（智星云 + 共绩）

- [x] AutoDL 注册完成；2026-10 全 GPU 无货，账号保留，不继续等。
- [ ] 注册智星云，完成学生/高校认证，问客服 **2×4090 48G 是否能开在同一台机器上**、A100 80GB 备选库存和学生优惠。
- [ ] 注册共绩算力，看 **2×4090 48G** 的库存、按秒计费规则；确认两张卡在同一台机器。
- [ ] 先各充 ¥100–200 试机，确认能开机、能 SSH、数据盘路径正确后再补；不要一次充太多。
- [ ] 创建最小 2 卡实例（同一台机器），跑 `nvidia-smi`、`torch.cuda.is_available()`、`df -h`，确认 GPU 和磁盘。
- [ ] 确认关机后是否还收 GPU 费、数据盘/镜像是否保留、共享存储怎么计费。
- [ ] 把 SSH 别名想好，例如 `zhixing-2x4090` / `gongji-2x4090`；密码/token 不要写进仓库。

Day 20 创建实例时用：

- 计费方式：按量/按秒；
- GPU：2×4090 48G（同一台机器）；如果只有 80G，用 A100/A800 80G × 1；如果只有单张 48G，先做冒烟测试；
- 数据盘：50GB 起（模型 3.4GB + 数据 ~2GB + checkpoint 若干，够用）；
- 镜像：PyTorch 2.x + CUDA 12.x 基础镜像（具体版本 Day 20 看 verl/vLLM 的要求再定）；
- 先在最小实例上装 uv、拉代码、下模型；配好后保存镜像，再跑 GPU 训练。

云端环境变量统一：

```bash
export HF_ENDPOINT=https://hf-mirror.com
export PYTHONUNBUFFERED=1
```

---

## Day 15 完成清单

代码和文档部分已经完成：

- [x] 项目骨架：`src/agentic_rl/`、`tests/`、`configs/`、`pyproject.toml`
- [x] 基座模型选定：Qwen3-1.7B，主实验非思考模式
- [x] 云平台方案：2×48G 同机实例（智星云 2×4090 48G 主用，共绩备用；A6000/A40 更稳）
- [x] 预算：100 卡时约 ¥240–330，上限 ¥450
- [x] 本地测试通过：`3 passed, 25 skipped`
- [x] 多卡检查脚本：`scripts/check_multigpu.py`
- [x] 智星云实例实机检查：A100-SXM4-80GB 可用，bf16 241.9 TFLOPS；但 15GB RAM 不够 GRPO
- [x] `PLAN.md` 勾选 Day 15，`AGENTS.md` 补平台信息

Day 20 前要确认的（不影响 Day 15 收尾）：

- [ ] 注册智星云和共绩（智星云已完成），确认 **2×4090 48G 是否能开在同一台机器**、实时价格和库存
- [ ] 确认训练实例内存 **≥16 vCPU / 64GB RAM**；当前 A100 实例只有 15GB，只做评测/小测试
- [ ] 先各充 ¥100–200 试机；确认能 SSH、数据盘路径、关机计费规则
- [ ] 当前 A100 实例检查完就关机；如果只有单张 48G 或只有 80G，把实际情况告诉我，我改 Day 20 的实例配置
- [ ] 是否提交并合并 `day15` 分支（按约定等你要求）

## Day 15 实例检查结果（智星云 A100 80G）

实际连上去检查的实例：

| 项目 | 结果 | 结论 |
|---|---|---|
| GPU | `NVIDIA A100-SXM4-80GB`，81920 MiB，ECC 开启，PCIe Gen4 x16 | 可用；**不是 A800**，型号和商品名不一致，建议问客服确认 |
| 算力 | bf16 8192×8192 矩阵乘 **241.9 TFLOPS** | 正常（A100 标称 312 TFLOPS） |
| 驱动 / CUDA | 550.127.05 / CUDA 12.4 | 用 cu124 的 PyTorch 轮子；不要直接装 cu128 |
| CPU / 内存 | 8 vCPU / **15GB RAM** + 5.9GB swap | **不够全参 GRPO**；官方 verl Qwen3-1.7B 示例要求 >64GB |
| 磁盘 | 196GB `/`，144GB 可用；只有 `/dev/vda3`，没有单独 `/data` | 容量够；没有独立数据盘，checkpoint 要备份 |
| 网络 | hf-mirror、GitHub、阿里云 PyPI 都能通 | 可用 |
| 软件 | 裸 Ubuntu 22.04；初始没有 pip/torch/tmux/curl/uv | 已装 curl/tmux/pip/uv，并建了 `/root/llm-check`（torch 2.6.0+cu124）做验证；正式环境建议直接用 PyTorch 镜像 |
| 多卡 | 单卡，`nvidia-smi topo -m` 只有 GPU0，NVLink inactive | 这台不能做多卡；2×4090 要另开实例 |

验证命令：

```bash
nvidia-smi
nvidia-smi topo -m
lscpu; free -h; df -h; lsblk
python3 -V
/root/llm-check/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

本地已配好免密 SSH alias `zhixing-a800`（host/port/密码不写进仓库）。

**结论：**

1. 这张 A100 80G 本身是好的，单卡**评测、baseline、小规模测试**可以用。
2. **15GB 内存是硬伤**，全参 GRPO 不要在这台机器上跑；Day 20 租实例时至少选 **16 vCPU / 64GB RAM**，2×4090 也一样。
3. 商品名写 A800、实际是 A100-SXM4-80GB，算力同级，单卡使用没影响；但计费和型号最好和客服确认。
4. 这台实例检查完就可以关机，别空转计费；如果平台支持在线升配，先升到 64GB 内存再考虑复用。
5. 没有独立 `/data` 盘；智星云云主机可以扩数据盘并自动挂到 `/data`，但当前 196GB 根盘也够用，关键 checkpoint 要拉回本地。

## 今天卡住的地方

- AutoDL 所有 GPU 无货，原计划的 A800 80GB 租不到。解决：改用智星云/共绩的 **2×48G 同机实例**，训练 FSDP=2、rollout vLLM TP=2；预算从 ¥400–500 降到约 ¥240–330。
- 还没确认：2×4090 48G 是否能开在同一台机器、实际库存和价格。Day 20 开机前必须确认；如果只有两张分开的单卡，就不能做 FSDP/TP。
- 多卡扩展效率未知：Day 24 冒烟测试测 1 卡/2 卡 step time；如果低于 1.3×，退回单卡 48G + offload 或 1×80G。
- **智星云当前实例只有 15GB 内存**，全参 GRPO 不够。解决：Day 20 租实例时至少 16 vCPU / 64GB RAM；这台单卡 A100 只用于评测/小测试。

## 明天要补的

- Day 16：实现 `rewards/answer.py`，重点覆盖 `\boxed{}` 嵌套、多个答案、千分位、分数/根号等价、无答案；去掉 `tests/test_answer.py` 的 skip。
- Day 20 前：注册智星云和共绩，确认 2×4090 48G 是否同机、实时价格，**并且内存至少 64GB**；确定基础镜像版本；把云端 bootstrap 脚本写好（安装 uv、verl、vLLM，下载 Qwen3-1.7B 和 GSM8K），以及多卡检查脚本（`nvidia-smi topo -m`、NCCL all-reduce、FSDP/TP 冒烟）。
- 实验设计里还有一个要确认的点：GSM8K test 对 Qwen3-1.7B 可能偏简单，主表同时看 GSM8K 和 MATH-500；如果 GSM8K 已经接近饱和，MATH-500 的提升更能说明问题。

## 5 分钟自测

1. 为什么主实验要显式 `enable_thinking=False`？不关会出什么问题？
2. 为什么不用 4090 24GB 跑 1.7B 的全参 GRPO？
3. 智星云/共绩哪些东西在关机后仍然收费？哪些会丢？
4. 为什么 Day 24 要先跑冒烟测试，而不是直接启动正式训练？
5. 如果 GSM8K 上 Qwen3-1.7B 已经很高、GRPO 涨得不多，应该看哪个指标来判断方法有效？
6. 为什么 48GB 卡有可能跑得动 1.7B 全参 GRPO？需要打开哪些省显存的开关？
7. 为什么 2×48G 的总显存是 96G，但不能简单当成一张 96G 卡用？
8. FSDP、DDP、TP 各切的是什么？verl 里 actor 和 rollout 分别用哪种？
