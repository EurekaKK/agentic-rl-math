# Day 20：云端环境（A100 80G 检查实例）

> 状态：环境、数据、冒烟都完成；全量 baseline 还没跑，Day 20 的勾选等明天。

## 这台机器是什么

- **单张 A100-SXM4-80GB**，驱动 595.84 / CUDA 13.2，Ubuntu 24.04
- **8 vCPU / 15GB RAM / 7GB swap / 196GB 根盘**，没有独立数据盘
- 这是 AGENTS 里记的「检查实例」规格：**能做评测和小测试，做不了 GRPO**
  （官方 verl Qwen3-1.7B 示例要求 >64GB 内存，Ray + vLLM + FSDP 在 15GB 上会 OOM）

## 装好的环境

| 组件 | 版本 | 说明 |
|---|---|---|
| Python | 3.12.3（系统） | venv 在 `/root/venv` |
| torch | 2.13.0+cu130 | `torch.cuda.is_available() = True` |
| vLLM | 0.32.0 | 冒烟通过 |
| transformers | vLLM 带的版本 | 只用来 apply_chat_template |
| 代码 | `/root/agentic_rl` | 本地仓库的 tar 包解压 |
| 模型 | `/root/data/models/Qwen3-1.7B` | 4.06GB，2 个 shard，safetensors 头校验通过 |
| 数据 | `/root/data/datasets/` | `gsm8k_test.parquet`（1319 题）、`math500_test.jsonl`（500 题） |

### 安装步骤（可复现）

```bash
# 1. 基础工具（裸 Ubuntu 镜像没有 curl/git/tmux/pip）
apt-get update && apt-get install -y curl git tmux python3-pip python3-venv \
  python3.12-venv ninja-build build-essential aria2

# 2. venv + uv（uv 从阿里云镜像装，比 pip 快）
python3 -m venv /root/venv
/root/venv/bin/pip install -i https://mirrors.aliyun.com/pypi/simple/ uv
/root/venv/bin/uv pip install --python /root/venv/bin/python \
  -i https://mirrors.aliyun.com/pypi/simple/ vllm sympy pyarrow

# 3. 模型（ModelScope 比 hf-mirror 快 10 倍；aria2 -x8 再快 40 倍）
aria2c -x 8 -s 8 -c -d /root/data/models/Qwen3-1.7B \
  https://www.modelscope.cn/models/Qwen/Qwen3-1.7B/resolve/master/model-00001-of-00002.safetensors \
  https://www.modelscope.cn/models/Qwen/Qwen3-1.7B/resolve/master/model-00002-of-00002.safetensors

# 4. 数据（hf-mirror 够用，文件小）
curl -sL -o /root/data/datasets/gsm8k_test.parquet \
  https://hf-mirror.com/datasets/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet
curl -sL -o /root/data/datasets/math500_test.jsonl \
  https://hf-mirror.com/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl
```

## 冒烟结果（`--limit 20`，greedy/0.7 混合，n 太小不算数）

| 方法 | 准确率 | 工具调用 | 轮数 | 错误 |
|---|---|---|---|---|
| zero-shot CoT（baseline 0） | 70.0% | 0 | 1.0 | 0 |
| ReAct prompt Agent（baseline 1） | 55.0% | **0.00** | 1.0 | 0 |

**baseline 1 一次工具都没调**，和 Day 19 在 0.5B 上的现象一致。原因见下面第 3 条。

## 三个踩坑 / 发现

### 1. 裸镜像缺 `ninja` + `g++`，flashinfer 直接崩

vLLM 0.32 用 flashinfer 做 top-k/top-p 采样，第一次运行要**现场编译** kernel：

```text
FileNotFoundError: [Errno 2] No such file or directory: 'ninja'
RuntimeError: Engine core initialization failed.
```

装 `ninja-build build-essential` 后正常。这类「装完能 import，但一跑就崩」的坑，
必须在冒烟里暴露，不能等正式评测。

### 2. 15GB 内存是这台机器的硬约束

vLLM 加载 1.7B 只占 3.2GB 显存，但 Ray/FSDP/rollout 起来后内存不够。这台只做评测；
GRPO 训练要 2×48G + ≥64GB 内存的机器。

### 3. Qwen3 的工具调用必须走 chat template 的 `tools=` 参数

纯文本 system prompt（哪怕带 one-shot 示范）时，1.7B **不会**输出 `<tool_call>`；
把工具 schema 传给 `apply_chat_template(tools=[...])` 后，同一个模型立刻输出：

```xml
<tool_call>
{"name": "python", "arguments": {"code": "total_eggs = 16\neggs_used = 3 + 4\n..."}}
</tool_call>
```

这决定了两件事：

- baseline 1 的 prompt 渲染要改成 `tools=` 版（`build_render` 加参数）；
- Day 29 接 verl 时本来就带工具 schema，格式和这个一致。

### 4. 顺手修的 bug

`generate_batch` 返回的是「每个 prompt 的 n 条」，`eval_react.py` 里没摊平成一条，
冒烟第一次跑直接 `AttributeError: 'list' object has no attribute 'text'`。
已修：`[samples[0] for samples in batched]`。

## 存储：算过账，什么都不留

平台的存储按**创建时的盘大小**计费，不看实际用了多少：这台开的是 200GB 系统盘，
所以停机保留磁盘是 200 × ¥0.0006/GB·h × 24h ≈ **¥2.88/天**；镜像报价 ¥2.4/天。
两个都比重建贵：

| 方案 | 成本 | 说明 |
|---|---|---|
| 停机保留磁盘 | ¥2.88/天（200GB 打底） | 闲置 1 天就超过重建的钱 |
| 保留镜像 | ¥2.4/天 | 还不能直接用于 2×4090 训练机 |
| 删掉重建 | ≈ ¥3.4–5.3 + 40 分钟 | A100 ¥8/h 或 2×4090 ¥5/h |

**临界点约 1.5 天**：闲置超过两天，重建更便宜。我们的节奏是一周开一次机，所以
**用完就释放，不留盘也不做镜像**。

下次开机的三个优化：

1. **系统盘选最小的**（能选 50GB 就别用 200GB）——存储按盘大小计费，模型 + 数据 + venv
   一共才 13GB，50GB 够；
2. 重建的 40 分钟里，35 分钟是 vLLM/torch 那 8GB 依赖下载，模型和数据 1–2 分钟
   （ModelScope + aria2 8 线程）；所以重建时间 ≈ 装 vllm 的时间；
3. 可选：把 `/root/venv` 打包（压缩后约 3–4GB）传到对象存储，按 ¥0.12/GB/月 量级算
   比磁盘便宜一个数量级，下次 2 分钟拉回来解压。前提是平台/账号有便宜的 OSS。

## 明天的待办

1. baseline 1 改 `tools=` 渲染，重跑 20 题，确认调用率 > 0；
2. 定评测温度和样本数（n=20 的 55% vs 70% 是噪声，不能下结论）；
3. 跑全量 GSM8K test（1319）+ MATH-500（500）的 baseline 0/1；
4. 写 `notes/day20.md` 的数字部分，勾 PLAN。
