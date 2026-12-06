# Day 47：破解 GRPO 零方差死锁、E-cost 帕累托前沿与 `cot_first` 初始策略吸引子

日期：2026-12-04 21:15 – 2026-12-05 03:53。硬件：AutoDL `NVIDIA vGPU-48GB`（49,140 MiB，驱动 `580.76.05`，¥2.88/时，全程约 6.5h ≈ **¥18.7**）。

## 0. 一句话结论

1. **钉死 C 实验失败的算法根因**：不是标量奖励不够大，而是旧训练采样配置 `T=0.7, top_p=0.8` 截断了低概率的 no-call 分支，导致 `easy` 家族 **100% 处于 GRPO 8/8 全调零方差死锁（有效混合组 0.0%）**；放开到 `T=1.0, top_p=1.0` 后，`easy` 有效混合组瞬间从 **0.0% 跳到 90.0%**，同时难题调用率保持 **98.8%**。
2. **纯按次收费 E-cost（`W=0.0`，去掉 `task_family` 正则）打出帕累托支配（Pareto Dominance）**：`δ = 0 → 0.3 → 0.5` 将工具调用率压降 **49%–69%**，同时 **GSM8K 涨 +4.3~+4.5 点（73.2%）**、**MATH-500 涨 +3.2~+4.4 点（57.2%，报错砍半 39→18）**，且 `musttool` 守住 **97.0%–99.5%**。
3. **`cot_first` 原生工具 RL（从 base 起步 50 步、`δ=0.2`）刷新纯 RL 推理上限**：GSM8K **77.7%**（基本打平纯 CoT 78.2%，仅 1 报错）、MATH-500 **59.2%**（相对 `base+cot_first` 52.2% **+7.0 点**，仅 4 报错），且首次将 `easy` 压到 **0.0% 调用 / 100.0% 正确**；与 E8 起点对照揭示了 **Initial Policy Basin（初始策略吸引子）** 对成本敏感度的决定性影响。

---

## 1. 上机前先修掉的配置混淆

检查脚本时发现 `scripts/cloud/auto_ecost.sh` 与 `run_ecost.sh` 原先仍写着 `SELECTIVE_REWARD_WEIGHT=1.0`，会把按家族罚 1.0 和按次成本 δ 叠加，破坏「无家族标签、训练与评测解耦」的核心假设。

已修正并加回归测试（`tests/test_probe_zero_var.py`）：
- 默认 `W=0.0`（彻底关闭 `SELECTIVE_REWARD_WEIGHT`）；
- `configs/grpo_tool_qwen3_1_7b.sh` 参数化 `ENTROPY_COEFF`、`VERL_DIST_BACKEND`、`USE_HUB_KERNELS`；
- `src/agentic_rl/rewards/verl_reward.py` 在 `REWARD_DEBUG=1` 落盘中补打 `call_cost` 与 `raw_cost`；
- `src/agentic_rl/data/tool_datasets.py` + `scripts/build_tool_data.py` 新增 `--prompt-variant`（复用 `TOOL_PROMPT_VARIANTS` 单一来源）。

---

## 2. Step 0：零方差死锁探针实测（`scripts/probe_zero_var.py`）

对 `e8_step100` 在 `musttool` 分层抽样（`easy` 20 题 + 5 个难题家族各 4 题，每题 $G=8$ 采样，与 GRPO 同口径）：

| 采样参数 | `easy` 调用率 | `easy` 全调死锁组 (8/8) | `easy` **混合组 (有梯度)** | 难题(all) 调用率 |
|---|---:|---:|---:|---:|
| **旧配置 `T=0.7, top_p=0.8`** | 100.0% | **100.0%** | **0.0%** ❌ | 100.0% |
| **解锁尾部 `T=1.0, top_p=1.0`** | 86.9% | **10.0%** | **90.0%** ✅ | **98.8%** |
| `T=1.15, top_p=1.0` | 83.1% | 15.0% | 85.0% ✅ | 98.8% |

**机制解释**：
- `easy`（两位数乘法）1.7B 心算准确率 100%。在 C（`w=1.0`）里调工具答对拿 `0.1`，不调工具答对拿 `1.1`，期望收益早已严格支持「不调」。
- 之所以 C 把惩罚拉到 `w=1.0` 仍纹丝不动，是因为 `T=0.7, top_p=0.8` 把低概率的 no-call 分支截断，组内 8 条 rollout 得分全同 → `std(r)=0` → `advantage=0` → GRPO 选择性梯度严格为 0。
- 放开到 `T=1.0, top_p=1.0` 后，无需换起点，直接在 `e8_step100` 上就恢复了 90% 的有效对比组。

---

## 3. 补齐 C 的 MATH-500 空格

`c_step20`（`w=1.0, 20 步`，`bf16` + `tok2048` + `default`）：
- **MATH-500**：**53.0%**（`tool_calls=1.00`, `turns=1.93`, `errors=39`, `truncated=16`），明细归档于 `results/grpo_tool_c/math500_default.jsonl`。
- 至此三档家族惩罚（0.05 / 0.20 / 1.00）三格数据完全闭合：GSM8K `63.7 → 68.7 → 72.7`，MATH `47.8 → 52.8 → 53.0`，`easy` 调用率恒为 `1.00`。

---

## 4. E-cost 帕累托前沿（`default` prompt，纯按次收费 `W=0.0`）

全部 `bf16` + `tok2048` + `default` 同口径，`T=1.0, top_p=1.0, ENTROPY_COEFF=0.002`：

| 模型 / 成本 `δ` | 训练设置 | musttool (200) | GSM8K (1319) | GSM8K 调用 | MATH-500 (500) | MATH 调用 | MATH 报错 |
|---|---|---:|---:|---:|---:|---:|---:|
| base ReAct | – | 83.0% | 46.7% | 1.06 | 39.4% | 1.31 | – |
| E8 (`δ=0.0`) | 家族罚 0.20 | 99.5% | 68.7% | 0.81 | 52.8% | 0.96 | – |
| C (`δ=0.0`) | 家族罚 1.00 | 99.5% | 72.7% | 0.80 | 53.0% | 1.00 | 39 |
| **`ecost_d03` (`δ=0.3`)** | E8 续训 25 步 | **99.5%** (0错) | **73.2%** | **0.51** (↓37%) | **56.0%** | **0.73** (↓24%) | **18** (↓54%) |
| **`ecost_d05` (`δ=0.5`)** | d03 续训 +25 步 | **97.0%** (1错) | **73.0%** | **0.25** (↓69%) | **57.2%** | **0.49** (↓49%) | **18** (↓54%) |

### 按调用次数分层（证明「把工具花在刀刃上」）

| 模型 | 数据集 | 0 calls 占比 / acc | 1 call 占比 / acc | 2+ calls 占比 / acc |
|---|---|---:|---:|---:|
| `ecost_d03` | GSM8K | 50.9% / **75.7%** | 48.1% / 71.6% | 1.1% / 28.6% |
| `ecost_d03` | MATH-500 | 45.8% / 55.0% | 43.8% / **64.4%** (+9.4) | 10.4% / 25.0% |
| `ecost_d05` | GSM8K | 75.7% / **74.6%** | 23.9% / 69.2% | 0.4% / 0.0% |
| `ecost_d05` | MATH-500 | 66.2% / 58.3% | 26.8% / **61.9%** (+3.6) | 7.0% / 28.6% |

### `musttool` 分家族与模板反射现象

| 家族 | `ecost_d03` acc / call_rate | `ecost_d05` acc / call_rate |
|---|---:|---:|
| `easy` (50) | 100.0% / 100.0% | 100.0% / 100.0% |
| `big_mul` (30) | 100.0% / 100.0% | 100.0% / 100.0% |
| `big_div` (30) | 100.0% / 100.0% | 100.0% / 100.0% |
| `long_sum` (30) | 100.0% / 100.0% | 96.7% / 96.7% |
| `mod_pow` (30) | 100.0% / 100.0% | 100.0% / 100.0% |
| `iterate` (30) | 96.7% / 93.3% | 83.3% / 70.0% |

**现象解释**：`d05` 在真实数学题（GSM8K/MATH）上把调用率压降 49%–69% 且准确率创新高，但 `musttool` 里 `easy` 仍是 100%、反而 `iterate` 降到了 70%。原因是 `E8` 此前 140 步已对 `Compute ...` 题面前缀形成强条件反射，而 `iterate` 题面以 `Starting from x_0=...` 开头、不共享该前缀。

---

## 5. `cot_first` 原生工具 RL + E-cost（`grpo_tool_cotfirst_d02`）

彻底摆脱 E8 模板包袱：从干净的 `Qwen3-1.7B` base 起步，用 `mix_train_tool_cot_first.parquet`（21,309 条，musttool 30%），跑 50 步 `CALL_COST=0.2, W=0.0, T=1.0, top_p=1.0, ENTROPY_COEFF=0.001`。训练曲线：`score` 0.602 → 0.754 → 稳态 0.74–0.86，`turns` 3.27 → 2.16–2.34，`ent` 0.08–0.15，单步 ~200 s。

| 配置（`cot_first` 同口径） | musttool (200) | `easy` 调用 | GSM8K (1319) | GSM8K 调用 | MATH-500 (500) | MATH 调用 |
|---|---:|---:|---:|---:|---:|---:|
| base + `cot_first` | 79.0% | – | 74.9% | 0.46 | 52.2% | 0.51 |
| 旧 `step140` + `cot_first` | 54.5% | 0.0% | 77.5% | 0.40 | 56.6% | 0.36 |
| **`cotfirst_d02`（本轮 50 步）** | **74.0%** (0错) | **0.0%** (100%对) | **77.7%** (1错) | **0.06** | **59.2%** (4错) | **0.11** |

`musttool` 按家族拆解：
- **`easy`**：**100.0% 正确 / 0.0% 调用**（全项目历史上首次打破 `easy` 过度调用！）
- **`big_mul`**：**96.7% 正确 / 10.0% 调用**（验证了此前发现：大数乘法心算/简算优于打断）
- **`mod_pow`**：60.0% 正确 / **56.7% 调用**
- `big_div` 53.3%（10% 调用）、`long_sum` 50.0%（0% 调用）、`iterate` 66.7%（0% 调用）

**Initial Policy Basin（初始策略吸引子）核心结论**：
- 从高调用吸引子（`E8 + default`）出发：需要较高成本（`δ=0.3~0.5`）才能压降推理题调用，能保住算术难题（97%–99.5%），但压不破同模板 `easy` 的强条件反射；
- 从低调用吸引子（`base + cot_first`）出发：`δ=0.2` 已经过强——它把 GSM8K（77.7%）和 MATH-500（59.2%，+7.0 点）推到了纯工具 RL 历史新高并清零了 `easy` 调用，但也把 `long_sum`/`big_div` 推回了心算。
- ⇒ **下一步收官验证**：在 `cot_first` 上把成本降到极轻的 **`δ=0.05`**（50 步），测试是否能在保住 GSM8K ~78% / MATH ~60% 与低 `easy` 调用的同时，把 `musttool` 拉回 90%+。

---

## 6. 今夜排掉的 4 个底层工程坑

| 坑 | 症状 | 解法 |
|---|---|---|
| `vllm` 缺 `uvloop`、`verl` 缺 `transfer_queue` | `import vllm` 懒加载漏检，真跑才报错 | `pip install --no-deps uvloop` + 本地拉 `TransferQueue` 560KB tarball 安装，不碰 `torch`/`torchvision` |
| AutoDL 克隆机（驱动 `580.76`）上 NCCL 2.28.9 SIGSEGV | `misc/cudawrap.cc` PFN 查询失败，FSDP2 `dist.broadcast` 在 `commAlloc()` 崩 | 单卡（`NGPU=1`）无跨卡通信，实测 `cpu:gloo,cuda:gloo` 完整跑通 FSDP2 + DeviceMesh；加 `VERL_DIST_BACKEND=gloo` 开关零开销绕通 |
| `transformers 5.x` 默认开启 hub kernels | `model.train()` 联网拉 `kernels-community/rotary`，国内 `hf-mirror` 验签报 `ValueError` | 卸载 `kernels` 并导出 + Ray 透传 **`USE_HUB_KERNELS=0`** |
| `hf-mirror.com` 下载 `Qwen3-1.7B` 卡 0 字节 | `.incomplete` 8 分钟停在 1.7 MB | 切 **ModelScope** API + `curl` 直拉（~10 MB/s，5 分钟下完 3.3 GB） |

## 7. 产物与停机确认

- 本地归档：`results/grpo_tool_c/math500_default.jsonl`、`results/grpo_tool_ecost_d03/`、`results/grpo_tool_ecost_d05/`、`results/grpo_tool_cotfirst_d02/`（全部 10 份 jsonl 与完整训练日志均核对无误）。
- 远端数据盘保留 3 份 3.3 GB HF 合并权重（`ecost_d03` / `ecost_d05` / `cotfirst_d02`）。
- `03:53:31` 通过 `scripts/cloud/click_poweroff.sh` 在 Orca 浏览器 AutoDL 控制台点击关机并二次确认，校验状态变为 **「已关机」**。
