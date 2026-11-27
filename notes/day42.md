# Day 42：好卡怎么开（Colab runtime 的容量真相）+ family_hint prompt

日期：2026-11-26（周四）。目标：Day 41 之后那批「只评测、不训练」的对照，加上 E8 的前置准备。

## 0. 一句话

**A100 是能开的，只是必须申请 `SHAPE_STANDARD`**：它给了 40GB 显存 + **83.5 GiB 系统内存** + 12 核，
比 Day 41 用的 L4（24GB / 52GB）还强；而 `SHAPE_HIGHMEM`（80GB 显存）当前分配池没有容量，
申请会静默失败。所谓「开不到好卡」是形状选错，不是配额。

## 1. Colab API 申请 GPU 的完整真相

### 1.1 报错信息骗人

MCP 的 `create_runtime` 只返回一句 `Precondition check failed.`，毫无信息量。
真正的错误在被创建出来的 **Operation** 里，而 Operation 在 **`v1`**、不在 `v1beta`
（用 `v1beta/operations/<id>` 查会拿到 Google 的 HTML 404，这个问题耗了我半小时）：

```
GET https://colaboratory.googleapis.com/v1/operations/<op-id>
→ {"done": true, "error": {"code": 9,
     "message": "CreateAssignment: generic::resource_exhausted:
                 assignWithRetry: after 1 retries: context deadline exceeded",
     "details": [{"@type": "google.rpc.ErrorInfo", "reason": "NO_RUNTIMES"}]}}
```

`reason=NO_RUNTIMES` = **该加速器的分配池当前没有机器**，后端试了 1 次就超时放弃。
不是配额、不是权限、不是「活跃 runtime 太多」。

### 1.2 实测矩阵（2026-11-26，Pro+，CU 余额 200+）

| 规格 | 结果 | 备注 |
|---|---|---|
| **A100 / SHAPE_STANDARD** | ✅ **4 秒落地** | 40GB 显存 + 83.5 GiB 内存 + 12 核，sm_80，bf16 原生 |
| A100 / SHAPE_HIGHMEM | ❌ `NO_RUNTIMES`（重试 3 次全失败） | 想拿 80GB 显存才会用到 |
| L4 / SHAPE_STANDARD | ❌ `NO_RUNTIMES` | 和 Day 31 那台不同，池子空了 |
| H100 / SHAPE_STANDARD | ❌ `NO_RUNTIMES` | |
| T4 / SHAPE_STANDARD | ✅ 50 秒 | 15.3GB 显存 + 12.7 GiB 内存 + 2 核 |
| T4 / SHAPE_HIGHMEM | ✅ 40 秒 | 51.0 GiB 内存 + 8 核 |
| CPU / SHAPE_STANDARD | ✅ | |

`list_runtime_specs` 里 11 个规格全部 `eligible: true`——**eligible 只表示「你有资格」，
和「现在有没有机器」完全是两件事**。

### 1.3 结论：怎么开卡

1. 首选 `A100 + SHAPE_STANDARD`。40GB 显存配 1.7B 的 GRPO 绰绰有余
   （Day 31 在 24GB 的 L4 上就带得动 `TRAIN_BS=32`），**不需要 HIGHMEM**：内存已经 83.5 GiB。
2. 拿到 `NO_RUNTIMES` 就过几分钟重试，或用 T4 顶上，**不要以为是配额用光**。
3. **必须换新 `requestId`（UUID4）**。失败后复用同一个 requestId 会命中幂等缓存，
   立刻返回同一个失败结果——Day 41 之后我在这里连踩两次。
4. 不用碰浏览器：API 能开 A100，全程 MCP/REST 就够。

## 2. 工具：`scripts/colab/runtime.py`

MCP 的 `execute_code` 单次上限 600s 会切断长任务，而且大文件不该塞进 tool call。
所以加了这个工具，走 runtime proxy 的 HTTP 接口，凭据从 `~/.pi/agent/mcp.json` 读（仓库里不留密钥）：

```bash
python3 scripts/colab/runtime.py list
python3 scripts/colab/runtime.py create A100/STANDARD        # 打印真实失败原因（NO_RUNTIMES 等）
python3 scripts/colab/runtime.py upload <runtime> <本地> <远端>
python3 scripts/colab/runtime.py download <runtime> <远端> <本地>
```

配合「`setsid nohup` 起任务 + 隔一会儿 download 日志」就是一套不怕断线的远程执行：
单次 execute_code 超时（实测超过 170s 就会被掐）也不影响后台任务。

## 3. 今天跑出来的格子

全部 **A100/bf16、`MAX_TOKENS=2048`、`max_model_len=8192`、默认 prompt**（除非另注）。
这四组数字才是「主方法 vs baseline 1」的正式口径——旧的 46.0% / 38.8% 是 tok1024 + ctx4096，不能直接相减。

### 3.1 GSM8K 全量 1319

| 配置 | acc | 调用率 |
|---|---|---|
| base | 46.70% | 0.97 |
| **ckpt sel140mix** | **63.68%** | 0.81 |
| ckpt rep1 / rep2 | 64.44% / 63.84% | 0.82 / 0.80 |
| ckpt（T4 / fp16 对照） | 62.93% | 0.82 |

⇒ **+16.98 点**，调用率 0.97 → 0.81。
方差底（E2）：同一配置三次 63.68 / 64.44 / 63.84，**标准差 ≈ 0.39**（极差 0.76）。
换机器+换精度（T4/fp16）额外再偏 0.75 点。
**所以 ±2.6 / ±4.4 这类结论的噪声地板是 ~0.4（同机）/~1.1（跨机）——可以写进结论。**

### 3.2 MATH-500

| 配置 | acc | 调用率 |
|---|---|---|
| base | 39.40% | 0.86 |
| **ckpt sel140mix** | **47.80%** | 0.75 |

⇒ **+8.40 点**。注：这是 sel140mix 第一次在 MATH 上被测量（Day 41 的 52.4% 是旧 step140 的口径）。

### 3.3 musttool 200 与 P1（`family_hint` 到底行不行）

| 配置 | acc | 调用率 |
|---|---|---|
| base + 默认 prompt | 83.0% | 1.00 |
| **ckpt + 默认 prompt** | **99.0%** | 1.00 |
| base + `family_hint` | 81.5% | 0.85 |
| **ckpt + `family_hint`** | **92.5%** | 0.83 |

按家族（ckpt）：

| 家族 | 默认 prompt | `family_hint` |
|---|---|---|
| big_div | 93.3% / 1.00 | 100% / 1.00 |
| big_mul | 100% / 1.00 | 100% / 1.00 |
| easy | 100% / 1.00 | 100% / **0.92** |
| iterate | 100% / 1.00 | 100% / 1.00 |
| **long_sum** | **100% / 1.00** | **50.0% / 0.00** |
| mod_pow | 100% / 1.00 | 100% / 1.00 |

⇒ **P1 判决：`family_hint` 失败。** 它确实把总调用率从 1.00 压到 0.83，但 `easy` 只降到 0.92，
而 **`long_sum` 整个家庭被压成「一次都不调」，准确率从 100% 塔到 50%**，总分 99.0 → 92.5。
一句话：**prompt 捷径只是在家族之间搬运气量，不是真的学会了选择。**

⇒ 所以 **E8（对称惩罚重训）是必要的**，不能拿 prompt 代替。

## 4. 踩到的坑

1. **`--dtype auto` 在 T4 上是错的**：torch 2.11 的 `is_bf16_supported()` 在 sm_75 上返回 True，
   vLLM 拿到 bfloat16 后直接报 "Bfloat16 is only supported on GPUs with compute capability ≥ 8.0" 退出。
   已修（`scripts/eval_react.py`：先查算力 ≥ 8.0 再问 torch）。
2. **评测 jsonl 是分批写的**：中途抓会读到严重偏差的阶段性数字。看进度只信 `summary_colab.txt`
   的最终行，别读半截 jsonl。
3. **算调用率时字段名是 `num_tool_calls`**。我一开始用 `tool_calls` / `n_tool_calls`，
   `get()` 拿到默认值 0，于是把「调用率 0.86」误报成 **0.00**——差点得出「T4/fp16 会让工具调用失效」
   这个错误结论。写聚合脚本时先用 `sorted(rows[0])` 看一眼字段名。
4. `make_bundle.sh` 之前只打两个 train parquet，**评测集一个都没打**（靠 Colab 侧现下）。
   已补 `gsm8k_test.parquet`，`math500_test.jsonl` 走通配符补上落盘副本。
5. MCP `execute_code` 单次约 170s 就被网络掐断（服务端 600s 的限制还没到，先死在 fetch 上）。
   长任务一律 `setsid nohup` 后台 + 事后 download 日志。
6. **`runtime.py run` 只打 stdout**，远端 python 报错全丢在 stderr 里，看起来像「什么都没干」。已修。
7. **gdown 在 Colab 上列目录会被 404 限流**（它 FAQ 里就写着），但**按单个 file id 下载是通的**。
   所以 `fetch_drive.py` 加了 manifest 模式：本地列目录生成 `{文件名: id}`，runtime 上按 id 拉。
8. **runtime 会被 Colab 回收**：T4 那台跑了约 1 小时直接 `Requested entity was not found`，
   已到手的明细只拉回过一格。已改成**每格跑完立即拉回本地**（`pull_results`）。

## 5. Drive 读不到，与「要不要挂载」的结论

**挂载在 API 创建的 runtime 上原理不通**，不是配置问题：

- `drive.mount()` → `_message.blocking_request('request_auth')` → `ipython.get_kernelapp().kernel.parent`，
  需要**浏览器前端**驱动的 kernel。从 shell 子进程调用直接 `AttributeError: 'NoneType' object has no attribute 'kernel'`。
- 退一步走 `drive._mount(..., ephemeral=False)`（跳过 request_auth）→ `ValueError: mount failed`。
- 再退一步查 ADC：`/content/.config/credentials.db` **不存在**（`no such table: credentials`），
  所以也没有 `gcloud` 那条路可走。

⇒ 可行做法只有一个：**你在 Drive 里把目录改成「知道链接的任何人」，我按 file id 下载**（已跑通，3.3GB 约 90 秒）。
不需要挂载，也不需要改 OAuth scope。

⇒ 落地做法（已跑通）：**你在 Drive 里把目录改成「知道链接的任何人」，我按 file id 下载**。
3.3 GB 约 90 秒，不需要挂载，也不需要改 OAuth scope。配合 `fetch_drive.py --manifest` 使用；
注意 Colab 上**列目录会被 404 限流**，所以 manifest 必须在本地生成。

## 6. E8 二步冒烟（A100，通过）

修复了 Day 41 那个「奖励根本没加载」的失效模式后，先把新开关验证到位再烧 7 小时：

- `[reward-debug]` 文件：`tool_w=0.0 selective_w=0.2 penalty_ratio=1.0 raw='0.2'`（三个 Ray worker 都有）；
- dump 的 score 出现 **−0.1** 这一档（= 0 + 0.1 格式 − 0.2 惩罚），旧口径只有 −0.05，不可能出现这个数
  → **对称惩罚真的生效了**；
- 训练集 `mix_train_tool.parquet` 在 A100 上重建：21309 条，musttool 30%；
- **耗时 191 s/步**（TRAIN_BS=32、fsdp2、offload 全开，峰值 37 GB 显存 / 32 GB 内存）
  → 140 步约 **7.4 h、约 110 CU**，比我一开始估的 4.5–5 h 贵。第二天开跑前要重估预算。

## 7. 下一步

1. 格 A/B/D/E 卡在 sel140mix 权重（`MyDrive/agentic_rl/hf/global_step_140`，3.4 GB）。
   要么给公开链接（卡上 `gdown` 拉），要么暂时跳过。
2. **E8（对称惩罚 140 步）不需要旧权重**，可从 base 训；A100 上约 7.4 h。
3. 空的 runtime 一律删掉：重建只要 1 条命令 + 5 分钟（`runtime.py create A100/STANDARD` +
   upload bundle + `setup_colab.sh`），比让它空转着烧 CU 划算。

## 8. 待验证

- `AGENTIC_RL_SELECTIVE_PENALTY_RATIO=1.0` 的 140 步：easy/big_mul 调用率能否压到 1.00 以下（E8）
- 新 ckpt + `family_hint`（格 D）是否同时保住 musttool 高分和低调用率
- fp16（T4）与 bf16（A100）在相同配置上的差异有多大——今天 83.0% 两边一致，是个好信号