# M4-Day 4：Agent RL 基础设施（Forge V2.0）+ 数据飞轮（MSynth / Mill）+ 工程核心深挖

> **核心主线**：万卡级长程 Agent RL 面临两大工程与数据死穴——系统侧的**长尾等待气泡 + 训推不一致（Train-Inference Mismatch）**，以及数据侧的**任务稀缺与 Reward Hacking**。MiniMax M4 通过 **Forge V2.0（半异步解耦 + 热恢复 + EPLB）+ MSynth/Mill（自动合成可验证环境与硬验证器）** 构建闭环，与本项目单卡 `verl`（FSDP2 + 隔离沙箱 + `response_mask=0` + `musttool` 造题 + RLVR）在第一性原理上完全同源。

---

## 1. 同步 Co-located vs 半异步解耦（`Forge V2.0` vs 本项目 `verl`）

- **同步 Co-located（本项目单卡）**：同一批卡分时复用（vLLM rollout 完一整批 → 休眠腾显存 → FSDP2 算 logprob 更新 → 同步权重回 vLLM）。
  - **扩到大规模的死穴——长尾木桶效应（Straggler Bubble）**：1000 条多轮 Agent 轨迹里 999 条 30 秒跑完，1 条 Coding Agent 陷入百轮 debug 跑 15 分钟 → 其余 999 张卡空转等待。
- **半异步解耦（MiniMax `Forge V2.0`）**：
  - 拆分独立的 Rollout 推理池与 Training 训练池：推理端持续跑环境交互并流式入队，训练端凑满 batch 即更新并异步推送新权重；
  - 配合本地 HBM 句柄守护进程（Checkpoint Service），故障推理节点 **~7 秒热恢复最新权重**不拖垮集群。
- **权重同步显存优化（对照本项目 Day 31 排雷）**：FSDP1 `get_per_tensor_param` 整模型聚合 + `fp32` offload 吃光 27 GB 锁页内存 OOM → 切 **FSDP2（DTensor）+ bf16** 逐张量流式同步，单卡省 **~17 GB RAM / ~11 GB VRAM**。

---

## 2. 2026 后训练高频隐形炸弹：Train-Inference Mismatch（训推不一致）

- **现象**：哪怕推理引擎（vLLM/SGLang）与训练引擎（FSDP/Megatron）加载同一份权重，同一 token 的 $\pi_{\text{infer}}(y_t)$ 与 $\pi_{\text{train}}(y_t)$ 仍有偏差，导致本该等于 `1.0` 的重要性采样比率 $r_t = \frac{\pi_{\text{train}}}{\pi_{\text{infer}}}$ 漂移，破坏 Clip 边界甚至训崩。
- **三大底层根因**：
  1. **算子与量化精度差异**：推理侧用 FP8/FlashInfer/PagedAttention，训练侧用 BF16/SDPA；浮点加法不满足结合律导致数值漂移；
  2. **MoE 路由边界跳变（2.74T MoE 最致命）**：Top-4 路由分数边界相差 `1e-4` 时，微小的数值误差会让同一个 token 在推理和训练被派给**完全不同的专家**，logits 剧烈分裂；
  3. **半异步策略过期（Staleness）**：长轨迹返回时训练端已更新数步，行为策略落后于当前策略。
- **工业界解法**：
  - **系统侧**：对齐训推精度/算子 + **MoE Routing Replay**（记录 rollout 选中的 Top-4 专家索引，训练前向强制走同 4 个专家）+ **Rollout-Driven EPLB**（用 rollout 路由热度动态平衡跨卡专家放置）；
  - **算法侧**：**Truncated Importance Sampling（TIS）** 截断极端失配样本 + **CISPO** 稳住梯度步长。

---

## 3. 多轮工具工程与 `response_mask = 0` 梯度真相（对照本项目代码）

- **隔离沙箱与异步并发（[python_exec.py](file:///Users/eureka/codes/llm/src/agentic_rl/sandbox/python_exec.py) / [python_tool.py](file:///Users/eureka/codes/llm/src/agentic_rl/tools/python_tool.py)）**：
  - 独立子进程 + `start_new_session=True` + 超时 `os.killpg` 连孙进程清理 + 环境变量清洗 + Linux `RLIMIT_CPU/AS/FSIZE`；
  - `verl` 的 `ToolAgentLoop` 跑在 `asyncio` 事件循环中，必须用 **`asyncio.to_thread`** 包装阻塞子进程（Day 29 实测 3 并发 `3.01s → 1.01s`）；
  - `BaseTool` 的 `create/execute/release` 是**每次工具调用**执行一次（非每条 rollout 一次），因此跨轮状态需存 `agent_data.extra_fields` 或显式采用无状态沙箱。
- **`response_mask = 0` 的双层梯度真相（[toy_mask_grad.py](file:///Users/eureka/codes/llm/learn/day31_mask/toy_mask_grad.py) 实测验证）**：
  - **`logits.grad[mask=0] == 0`**：工具输出位置不产生自身策略梯度 loss，绝不逼模型去背诵沙箱输出；
  - **`embedding.grad[mask=0] != 0`**：后续轮次 assistant token（`mask=1`）通过因果注意力 attend 到工具输出位置的 K/V，优势梯度反向穿过这些位置传回隐状态与 Embedding——**模型正是靠这条梯度学会“读懂报错并自我修正”**。

---

## 4. 数据飞轮与硬验证器：`MSynth` + `Mill` vs 本项目 `musttool` + RLVR

- **环境难度分布决定有效梯度**：
  - 本项目在纯 GSM8K/MATH 上 **87.5% 的题不调工具也能做对**（轨迹全对/全错无区分度）→ 纯 0/1 RL 关死工具（`musttool` 崩到 54.5%）；主动构造 6 家族 `musttool` 制造“不调必错、调对秒杀”的精准梯度区后，工具能力升至 99.5% → MOPD 100%；
  - MiniMax M4 的 **`MSynth`** 将这一逻辑工业化：自动从海量代码仓、终端环境、桌面应用挖掘并打包高难可复现任务，并投入 **~15% 研发算力**让早期 M4 参与自我数据合成与根因分析。
- **硬验证器防 Reward Hacking**：
  - 本项目拒绝“成功跑 Python 就加分”（极易被对 `11×9` 执行 `print(1)` 刷分），坚持 sympy 等价终局可验证奖励 + 按次成本 `−δ×n_calls`；
  - MiniMax M4 的 **`Mill`** 验证子系统为合成任务绑定可执行单元测试、运行时/像素级校验与证据核查，滤除假阳性噪声，保证 RL 奖励信号干净可信。

---

## 5. 面试 60 秒自测定稿口径

1. **Q：多轮 Agent RL 扩到大规模时同步架构为何效率低？半异步为何引发训推不一致（尤其在 MoE 上）？**
   > 同步 Co-located 架构在大规模多轮 Agent 上有严重的长尾木桶效应——整批要等最慢那条百轮轨迹跑完才能更新，大量卡空转。`Forge V2.0` 改为半异步解耦后消除气泡，但会引出训推不一致（Train-Inference Mismatch）：① 推理侧量化/算子（FP8/FlashInfer）与训练侧（BF16/SDPA）数值漂移；② MoE 路由边界对微小误差极其敏感，推理和训练可能把同一个 token 派给不同专家；③ 半异步策略过期（Staleness）。工业界通常系统侧用 **MoE Routing Replay** 对齐路由、算法侧用 **TIS + CISPO** 稳住重要性采样比率。
2. **Q：多轮 RL 里工具输出设 `response_mask=0` 后，`logits.grad` 和 `embedding.grad` 分别是多少？为什么？**
   > `logits.grad` 严格为 **0**，因为该位置不计入 loss，避免逼模型去背诵沙箱环境输出；但 `embedding.grad` **非 0**，因为后续 assistant 轮次（`mask=1`）会通过因果注意力读取工具输出位置的 K/V，策略优势梯度沿着注意力权重反向传回这些位置的隐状态和 Embedding，这正是模型能学会“看懂工具返回和报错并修正下一步”的根本原因。
3. **Q：为什么 Agent RL 的天花板取决于任务合成（`MSynth`）和硬验证器（`Mill`/RLVR）？**
   > RL 依赖同题轨迹间有区分度的奖励信号才能产生有效梯度。如果题目太简单或太难（全对/全错无方差），或者奖励存在漏洞（比如给“执行代码就加分”诱发 `print(1)` Reward Hacking），再好的算法公式也训不出能力。就像我项目里纯 GSM8K/MATH 有 87.5% 不调工具也能对导致纯 RL 关死工具，直到自建 `musttool` 基准制造有效梯度、并坚持 sympy 终局硬验证 + 按次成本 `−δ×n_calls`，才真正打通选择性调用并经 MOPD 做到 100%。
