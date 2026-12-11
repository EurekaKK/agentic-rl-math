# M4-Day 2：后训练 RL 算法谱系（PPO → DPO → GRPO → Dr. GRPO / DAPO → MiniMax CISPO）

> **核心主线**：大模型后训练从离线偏好（DPO）全面走向可验证奖励的在线 RL（RLVR）。从 PPO 到 GRPO、Dr. GRPO、DAPO 再到 MiniMax M1/M4 的 **CISPO**，每一代算法演进都死磕三个根本问题：**显存开销（去 Critic）、梯度有效性（消灭长度偏差 / 零方差死锁 / Clip 杀梯度）、探索与效率平衡（防熵崩 + 成本感知奖励与正负序保持）**。

---

## 1. PPO / DPO / GRPO 核心对照

| 算法 | 优势估计 $A_t$ | 采样范式 | 显存开销 | 核心局限 |
|---|---|---|---|---|
| **PPO** | 独立 Critic 估 $V(s_t)$ + GAE | On-Policy | 4 模型常驻（Actor/Ref/Critic/RM） | Critic 显存翻倍且在稀疏终局奖励下难训准 |
| **DPO**（Day 13） | 闭式解消去 RM，对比 `(chosen, rejected)` | **Off-Policy** | 极省（Actor + Ref） | 离线数据写死，无法在线试错纠错，受限分布偏移 |
| **GRPO**（Day 21） | **去 Critic**：同题采 $G$ 条轨迹，组内 $A_i=\frac{r_i-\text{mean}}{\text{std}+\epsilon}$ | On-Policy | 省掉整个 Critic | 存在长度偏差、难度偏差、零方差死锁、Clip 杀梯度 |

- **Importance Sampling（重要性采样）**：复用同一批旧策略 $\pi_{\text{old}}$ 采出的轨迹做多次 mini-batch 更新时，需乘比率 $r_t(\theta)=\frac{\pi_\theta(a_t)}{\pi_{\text{old}}(a_t)}$ 保证梯度期望无偏。
- **KL 估计量 `k1` vs `k3`（[grpo_math.py](file:///Users/eureka/codes/llm/learn/day21_grpo/grpo_math.py#L35-L48)）**：
  - `k1` = $\log\frac{\pi_\theta}{\pi_{\text{ref}}}$：单样本可正可负、方差大；
  - `k3`（`low_var_kl`）= $\frac{\pi_{\text{ref}}}{\pi_\theta} - \log\frac{\pi_{\text{ref}}}{\pi_\theta} - 1 \ge 0$：由 $x-\ln x-1\ge 0$ 恒非负、方差极小，GRPO 中直接加在 loss 上。

---

## 2. GRPO 的 4 大隐蔽毛病与 Dr. GRPO / DAPO 的修复

1. **长度偏差（Length Bias）**：
   - 原版 GRPO 先在每条轨迹内除以 $|o_i|$ 再对组内求平均 → 10 token 答对每 token 权 `+0.1`，1000 token 答错每 token 仅罚 `-0.001` → 诱导模型“答错时越写越长摊薄惩罚”；
   - **修法（Dr. GRPO / DAPO / 本项目 `loss_agg_mode=token-mean`）**：全局有效 token 平权求均值 $\frac{1}{\sum_i|o_i|}\sum_{i,t}$。
2. **难度偏差（Difficulty Bias）**：
   - 二值奖励 $\text{std}=\sqrt{p(1-p)}$ 会给极易/极难题（7对1错或1对7错）放大 ~1.5× 梯度；Dr. GRPO 去掉分母 `std`，直接用 $r_i - \text{mean}$。
3. **组内零方差死锁（Zero-Variance Deadlock）**：
   - 同题 $G$ 条轨迹得分全同 → `std=0` → `A_i=0` → 整组梯度严格为 0；
   - **DAPO 修法**：**Dynamic Sampling（`filter_groups`）** 丢弃全对/全错废组重采；
   - **本项目实战**：惩罚翻 20 倍 `easy` 调用率不动 → 30 秒探针抓出 `T=0.7, top_p=0.8` 截断尾部 no-call 分支致 20/20 题 8/8 死锁（混合组 **0%**），解锁 **`T=1.0, top_p=1.0`** 后混合组瞬间升至 **90%**。
4. **熵崩（Entropy Collapse）**：
   - 对称 Clip `[0.8, 1.2]` 制造“强者恒强”：高频词（$\pi_{\text{old}}=0.80 \to 0.96$）绝对概率暴涨 `+0.16`，而低概率探索/拐点词（如 `"Wait"`、`<tool_call>`，$\pi_{\text{old}}=0.01 \to 0.012$）仅挪 `+0.002` 就被截断 → 探索窒息、熵断崖下跌；
   - **DAPO 修法（Clip-Higher）**：非对称放宽上界 $\epsilon_{\text{high}}$（如 `0.28`）。

---

## 3. MiniMax CISPO：只截断权重、永不断梯（逐行求导对比）

### 3.1 公式对比（设 $A_t > 0$）
- **PPO / GRPO**：
  $$J_{\text{PPO}}(\theta) = \min\Big(r_t(\theta) A_t,\ \text{clip}(r_t(\theta), 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}) A_t\Big)$$
- **MiniMax CISPO（Clipped Importance Sampling Policy Optimization）**：
  $$J_{\text{CISPO}}(\theta) = \text{sg}\Big(\text{clip}\big(r_t(\theta), 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}\big)\Big) \cdot A_t \cdot \log \pi_\theta(o_t \mid q, o_{<t})$$
  （`sg` = stop-gradient，即 PyTorch `.detach()`）

### 3.2 梯度对比
| 状态 | PPO / GRPO 梯度 | MiniMax CISPO 梯度 |
|---|---|---|
| **未越界**（$r_t \in [1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}]$） | $r_t(\theta) A_t \nabla_\theta \log\pi_\theta$ | $r_t(\theta) A_t \nabla_\theta \log\pi_\theta$（**100% 严格等价**） |
| **越界**（如 $r_t = 2.0 > 1+\epsilon_{\text{high}}$） | **$\mathbf{0}$**（Token Dropping，彻底丢弃该 token！） | **$(1+\epsilon_{\text{high}}) A_t \nabla_\theta \log\pi_\theta \neq 0$**（**保留方向，步长倍率安全封顶**） |

> **核心意义**：长思维链和 Agent 工具调用高度依赖 `"Wait"`、`"However"`、`<tool_call>` 等低概率拐点 token。PPO/GRPO 一越界就砍断梯度，导致关键拐点学不动；CISPO 通过 `detach()` 只截断重要性采样系数，**既保留全部 token 的优化方向，又把更新幅度封顶防炸梯度**，成为 MiniMax M4 万卡级 RL（占预训练算力 20%–21%）的稳定底座。

---

## 4. MiniMax M4 效率惩罚与本项目 E-cost 对照

- **M4 做法**：在 RLVR 结果奖励上叠加 **Joint Reasoning & Turn Penalties**（思考长度 + 工具轮数惩罚），同时严格遵守 **Positive-Negative Ordering Preservation（正负样本序保持）**——**长/多调但答对的轨迹，最终得分永远必须高于短/0调用但答错的轨迹**。
- **本项目映射**：E-cost 公式 `score = 1.0×acc + 0.1×fmt − δ×n_calls` 若 `δ ≥ 1.0`，调 2 次答对（`-0.9`）反而不如 0 调用瞎猜答错（`0.0`），直接破坏正负序保持；控制在 `δ ∈ [0.05, 0.5]` 下则在不伤正负序的前提下，把调用砍降 **49%–69%** 同时准确率反涨。

---

## 5. 面试 60 秒自测定稿口径

1. **Q：CISPO 和 PPO/GRPO 只差一个 `detach()`，未越界和越界时梯度有何区别？为什么对长推理和工具调用重要？**
   > 未越界时两者梯度完全等价（都是 $r_t A_t \nabla\log\pi_\theta$）。核心差异在越界后：PPO/GRPO 截断整个目标函数，越界后导数直接归零（Token Dropping），会把 `"Wait"`、`<tool_call>` 这类初始低概率但极其关键的拐点 token 锁死；而 CISPO 用 stop-gradient 只把重要性采样权重封顶在 $1+\epsilon_{\text{high}}$，**越界后依然保留 $\nabla\log\pi_\theta$ 的优化方向、同时控制最大步长防梯度爆炸**，大幅提升长推理与工具调用的样本效率。
2. **Q：GRPO 为什么容易熵崩？零方差死锁怎么发生、怎么解？**
   > 对称 Clip `[0.8, 1.2]` 下高频词（`0.8→0.96`）绝对概率暴涨 `+0.16`，而低概率探索词（`0.01→0.012`）只挪 `+0.002` 就被截断归零，导致强者恒强、探索窒息（DAPO 用 **Clip-Higher** 放宽上界缓解）。零方差死锁则是同题 $G$ 条轨迹得分全同导致 `std=0`、整组梯度为 0：DAPO 用 **Dynamic Sampling** 过滤全 0 方差组重采；我在项目里用 30 秒探针定位是 `T=0.7, top_p=0.8` 截断尾部 no-call 分支所致，放开到 **`T=1.0, top_p=1.0`** 后 `easy` 有效混合组直接从 **0% 升至 90%**。
3. **Q：设计工具轮数或推理长度惩罚时最致命的坑是什么？**
   > 最致命的坑是破坏 **正负样本序保持（Positive-Negative Ordering Preservation）**——如果惩罚权重过大，让“短/少调用但答错”的得分反超“长/多调用但答对”，模型就会为了省惩罚宁可乱猜也不敢思考或调工具。比如我的 E-cost 里 `δ` 必须严格小于正确奖励（实测选 `0.05–0.5`，绝不能 `≥1.0`），才能既保住正负序又打出准确率-成本帕累托前沿。
