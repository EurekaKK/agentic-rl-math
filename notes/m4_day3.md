# M4-Day 3：Scale-Out 专家 RL → Scale-In 多教师在策略蒸馏（MOPD）+ LoRA / 量化八股

> **核心主线**：多领域联合 RL 必然遭遇跨任务干扰（双盆地互斥 / 跷跷板效应），离线老师 SFT 必然遭遇暴露偏差（Exposure Bias）与分布偏移。MiniMax M4 通过 **先并行训出 28 个专家（Scale-Out）→ 再用多教师在策略蒸馏 MOPD 融回单模型（Scale-In）** 破局；本项目用同一范式在 1.7B 上亲手写 [src/agentic_rl/distill/mopd.py](file:///Users/eureka/codes/llm/src/agentic_rl/distill/mopd.py)，40 步 / 18 分钟即打出 `musttool 100%` + 三榜均分 77.0% 第一。

---

## 1. 为什么说本项目实证了「双盆地互斥（Initial Policy Basin）」？

**铁证（四组完全控制变量对照）**：`ecost_d03/d05` 与 `cotfirst_d02/d005` 使用**同一份混合训练集（70% GSM8K/MATH + 30% musttool）、同一个奖励公式（`1.0*acc + 0.1*fmt - δ*n_calls`, `W=0`）、同一套解锁采样（`T=1.0, top_p=1.0`）**，仅初始策略/prompt 不同，把成本旋钮 `δ` 横跨 **10 倍**扫参却始终跨不过势垒：

| 盆地（初始策略起点） | 扫参方向 | 结果表现 | 结论 |
|---|---|---|---|
| **盆地 A**：高调用起点（`E8 + default`） | **猛加惩罚** `δ: 0 → 0.3 → 0.5` | `musttool` 死守 `99.5%→97.0%`，`easy` 仍 100% 调；GSM8K/MATH 停在 `73.0% / 57.2%` | 怎么加罚都推不进“高推理+零冗余”盆地 |
| **盆地 B**：低调用起点（`base + cot_first`） | **猛减惩罚** `δ: 0.20 → 0.05`（降 4 倍） | GSM8K/MATH 冲到 `77.9% / 60.4%` 且 `easy` 清零 `0%`；但 `musttool` 停在 `74.0%→70.5%` | 怎么放宽都推不进“算术难题全调”盆地 |

> **一句话定位**：单靠微调混合 RL 里的标量奖励权重 `δ`，跨不过两个初始策略盆地之间的势垒——这正是 MiniMax M4 放弃大锅联合 RL、转向「分领域专家 RL + MOPD」的第一性原因。

---

## 2. 离线 SFT vs 离策略蒸馏 vs 在策略蒸馏（MOPD）

- **离线老师 SFT（如本项目 `S3-teacher`）的致命伤：Exposure Bias（暴露偏差）+ 分布偏移**
  - 训练时用 Teacher Forcing 喂给学生老师写的完美上文；推理时学生必须接**自己生成的上文**，一旦首 token 走偏就跌入未见过状态，步步错（实测 `S3-teacher` 初始 loss 7.8–9.7，开 `--fp32-master` 仍 0/5 发不出 `<tool_call>`）。
- **On-Policy Distillation（MOPD）**：学生全程用统一接口（`cot_first`）**自己与真实沙箱交互生成多轮轨迹**（轨迹 100% 在学生自身分布上，彻底消灭 Exposure Bias），再按题型路由给冻结的对应专家老师，在每个 assistant token 上给逐 token 稠密监督。

---

## 3. FKL vs RKL vs JSD 数学与工程对比（对照 [mopd.py](file:///Users/eureka/codes/llm/src/agentic_rl/distill/mopd.py#L116-L152)）

| 散度 | 公式 | 权重决定者 | 几何直觉 | 优缺点与适用场景 |
|---|---|---|---|---|
| **Forward KL** | $\sum_v P_T(v)\log\frac{P_T(v)}{P_S(v)}$ | 老师 $P_T$ | **Mode-Covering（雨露均沾）** | 能强力拉起学生极低概率动作（如 `<tool_call>`），但面对双峰老师小模型易摊平分布胡说 |
| **Reverse KL**（**MiniMax M4**） | $\sum_v P_S(v)\log\frac{P_S(v)}{P_T(v)}$ | 学生 $P_S$ | **Mode-Seeking（锁死尖峰）** | 绝不给垃圾词分配概率；在学生采样轨迹 $y_t\sim P_S$ 上等价于稠密策略梯度优势 **$A_t = \log P_T(y_t\mid s_t) - \log P_S(y_t\mid s_t)$**，无需算 150K 全词表求和，直接复用万卡 RL/CISPO 引擎 |
| **Generalized JSD**（**本项目默认**） | $\frac{1}{2}D_{\text{KL}}(P_T\|M)+\frac{1}{2}D_{\text{KL}}(P_S\|M)$ | 混合 $M=\frac{P_T+P_S}{2}$ | **两者折中（有界 $\le\log 2$）** | 前期借 FKL 一步拉起低概率 `<tool_call>`，后期借 RKL 防分布发散；配合 `chunk_size=512` 分块过 `lm_head` 显存直降 10×+ 且与全矩阵严格等价 |

### 本项目跨 Prompt 多轮对齐要点（[mopd.py:70-175](file:///Users/eureka/codes/llm/src/agentic_rl/distill/mopd.py#L70-L175)）
- 学生用 `cot_first` prompt、算术专家 `T_tool` 用 `default` prompt，各自拼上同一段多轮 `response_ids`；
- 预测 `response[i]` 的 hidden 分别取自各自 `resp_start + i - 1`，实现 1-to-1 跨 Prompt 逐 token 对齐；
- **绝不是在 `<tool_response>` 前截断丢弃后续轮次！** 而是整条多轮轨迹保留进上下文，仅用 **`response_mask = 0` 屏蔽工具输出段**、所有轮次的 assistant token 均设 `1` 参与蒸馏。

---

## 4. 春招高频基础八股：LoRA & 浮点精度/量化

### 4.1 LoRA（$h = W_0 x + \frac{\alpha}{r} B A x$）
- **初始化**：$A$ 随机（Kaiming/高斯）初始化、$B$ 初始化为 0 → 保证第 0 步 $\Delta W=BA=0$ 不破坏预训练起点；**不能 $A, B$ 全为 0**，否则 $\frac{\partial L}{\partial A}=B^\top(\cdots)=0,\ \frac{\partial L}{\partial B}=(\cdots)A^\top=0$ 梯度永久死锁；
- **缩放 $\frac{\alpha}{r}$**：调整秩 $r$ 时稳定更新幅度、减少重调 LR；部署前可合并权重零推理延迟。

### 4.2 浮点格式与混合精度（`--fp32-master`）
- **FP16**（1+5+10）：指数位仅 5 位，最大值仅 `65504`，极易溢出 NaN（需 Loss Scaling）；
- **BF16**（1+8+7）：指数位与 FP32 相同几乎不溢出，但尾数仅 7 位（1.0 附近 ULP $\approx 0.0078$），小梯度更新会被四舍五入吞没 → 因此需要 **FP32 Master Weight**（前向/反向用 BF16 提速，优化器用 FP32 精细累加）；
- **FP8 (E4M3)**（1+4+3）：2025–2026 大模型训练与 KV/权重推理标配，带宽减半。
- **主流 PTQ/QLoRA 一句话区分**：**GPTQ**（二阶海森逐列量化+误差补偿）、**AWQ**（按激活保护 1% 显著权重通道）、**SmoothQuant**（乘除缩放因子把激活离群值难度平滑转移给权重实现 W8A8）、**QLoRA**（NF4 + Double Quant + Paged Optimizers）。

---

## 5. 面试 60 秒自测定稿口径

1. **Q：FKL / RKL / JSD 的区别？为什么 M4 用 Reverse KL 而你用分块全词表 JSD？**
   > FKL 以老师概率加权呈 Mode-Covering（雨露均沾），容易把小模型拉平发散；RKL 以学生概率加权呈 Mode-Seeking（锁死尖峰），避免胡说；JSD 兼具两者且以 $\log 2$ 为上界。MiniMax M4 在 2.74T 万卡 RL 引擎里算 150K 全词表求和代价太高，用采样型 Reverse KL 等价于逐 token 稠密优势 $A_t = \log P_T(y_t|s_t) - \log P_S(y_t|s_t)$，只取单个采样 token 的 logprob 差即可直接复用 RL 引擎；我的 1.7B 项目单卡即可按 `chunk_size=512` 分块过 `lm_head`（省 10× 显存且数学严格等价），选全词表 JSD 既能在第 1 步拉起低概率 `<tool_call>`，又在后期防止分布发散。
2. **Q：为什么 `S3-teacher` 离线 SFT 三次全败，MOPD 仅 40 步就 `musttool 100%`？跨 Prompt 怎么对齐多轮轨迹？**
   > 离线 SFT 受限于 Exposure Bias 和外部老师分布偏移，学生推理时一旦前缀微偏就发不出 `<tool_call>`（开 `--fp32-master` 仍 0/5）；MOPD 让学生自己在真实沙箱里 rollout（100% On-Policy），加上逐 token 稠密监督信息密度远高于稀疏 0/1 RL，40 步即融合成功。跨 Prompt 对齐时，学生和 `T_tool` 各自拼上不同 system prompt 后，分别从各自 `resp_start - 1` 切出预测区间严格 1-to-1 对齐，并**保留完整多轮上下文，只将 `<tool_response>` 工具输出段的 `response_mask` 设为 0**，保证后续轮次照常学且不学脏数据。
3. **Q：LoRA 初始化为什么不能全 0？BF16 相比 FP16 好在哪，为何还要 `--fp32-master`？**
   > LoRA 要求 $B=0$ 保证起点 $\Delta W=BA=0$ 不破坏预训练权重，但不能 $A, B$ 全为 0 否则双向链式梯度互相乘 0 死锁。BF16 相比 FP16 拥有 8 位指数位（与 FP32 同动态范围、几乎不溢出），但尾数只有 7 位分辨率粗糙，小学习率更新会被 ULP 四舍五入吞没，因此必须用 FP32 Master Weight 精细累加参数更新。
