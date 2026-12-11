# M4-Day 1：超稀疏 MoE + MSA2 + MFlashKV（架构、KV 显存墙与核心八股）

> **核心主线**：大模型 Prefill 阶段偏 Compute-Bound，**Decode 阶段（尤其长上下文多轮 Agent）被 HBM 容量墙与带宽墙卡死（Memory-Bound）**。MiniMax M4（2.74T 总参 / 66B 激活，原生 1M 上下文）通过 **超稀疏 MoE + MSA2（算法层压缩与稀疏）+ MFlashKV（存储层 SSD 卸载与异步预取）** 软硬件协同打穿显存墙。

---

## 1. 两笔八股底账：KV Cache 显存账与 FlashAttention

### 1.1 KV Cache 显存公式（必会手算）
$$\text{KV}_{\text{bytes}} = 2_{\text{(K和V)}} \times N_{\text{layer}} \times n_{kv} \times d_h \times L \times b$$

- **对照本项目 Qwen3-1.7B**（$N_{\text{layer}}=28,\ n_q=16,\ n_{kv}=8,\ d_h=128,\ b=2\text{B (bf16)}$）：
  - 单 token 全层 KV = $2 \times 28 \times 8 \times 128 \times 2 = 114,688\text{ B} \approx \mathbf{112\text{ KiB/token}}$；
  - 单条 `40960` 满长序列需 ~4.4 GB，叠加 GRPO 并发 rollout 直接打爆 24G L4 显存（项目中靠压低 `max_model_len=4352` 稳住）。
- **对照 MiniMax M4（2.74T，68 层，MSA2 共享单向量 $K=V, n_{kv}=1, d_h=256$）**：
  - 单 token 全层 KV：`bf16` 下仅 $68 \times 1 \times 256 \times 2 = \mathbf{34\text{ KiB}}$，`fp8` 下仅 **17 KiB**——参数大 1600 倍，单 token KV 反而是 Qwen3-1.7B 的 **1/3 ~ 1/6**。

### 1.2 FlashAttention 核心原理（IO-Aware）
- **痛点**：GPU 的 **HBM（大而慢，~1–3 TB/s）** 与片上 **SRAM（极小极快，~20 TB/s）** 速度差一个数量级。标准 Attention 反复把 $O(N^2)$ 的 $S=QK^\top$ 和 $P=\text{softmax}(S)$ 写回/读出 HBM，严重 Memory-Bound。
- **两板斧**：
  1. **Tiling（分块）**：$Q, K, V$ 切块进 SRAM 计算并直接累加输出，**绝不把 $N\times N$ 矩阵写回 HBM**；
  2. **Online Softmax（在线反悔修正）**：逐块维护全局最大值 $m$、分母 $l$ 与未归一化输出 $O^{\text{num}}$；新块到来更新 $m_{\text{new}}=\max(m_1, m^{(2)})$ 时，给旧分母和旧分子整体乘上标量 $e^{m_1 - m_{\text{new}}}$，由指数律与全矩阵 Softmax **数学上严格等价**，显存从 $O(N^2)\to O(N)$。
- **反向省显存（Recomputation）**：前向只存长度 $N$ 的 $(m, l)$，反向在 SRAM 内分块现算 $S, P$，用廉价算力换昂贵 HBM 读写。
- **项目映射**：verl 配置 `attn_implementation=sdpa` 走融合 kernel；`use_dynamic_bsz + use_remove_padding` 去 padding 打包把 ref 前向从 `317s → 19s`（16.7×）。

---

## 2. 注意力与 KV 压缩四代演进：MHA → GQA/MQA → MLA → MSA2 + MFlashKV

| 代际 | 代表 | 核心机制 | 单 token KV | 核心局限 / 突破 |
|---|---|---|---|---|
| 1 | **MHA**（Day 4/6 手写） | $n_{kv}=n_q$ | 100% | 长上下文直接爆 HBM |
| 2 | **GQA / MQA**（Qwen3 / LLaMA） | 多 Q 共享少 KV（Qwen3: 16Q/8KV） | $n_{kv}/n_q$ | 1M 上下文 + 多轨迹仍爆 HBM，且 Decode 仍扫全序列 |
| 3 | **MLA**（DeepSeek-V2/V3） | 低秩潜向量 $c_t^{KV}$ 缓存 + 矩阵吸收 | ~5%–10% | Decode 仍需扫描全部 $L$ 个历史 token |
| 4 | **MSA2 + MFlashKV**（MiniMax M4） | **算法层 MSA2**：128Q 共享 1KV（$K=V$ 合体, $d_h=256$）+ **16-token 块稀疏**（每步动态挑 Top-K 块）+ **提前 2 层 Lookahead 索引**<br>**存储层 MFlashKV**：冷 KV 按 **4 KiB 页对齐**卸载至 NVMe SSD + 异步预取 | **34 KiB (bf16) / 17 KiB (fp8)** | 硬件协同：`16×256×1B(fp8)=4 KiB` 零读放大；SSD 微秒级读延迟隐藏在前两层计算背后，在 HBM 受限国产卡上跑通 1M 上下文 |

> **分工口诀**：**MSA2 负责“少存（KV 合体）+ 少看（Top-K 块稀疏 + 提前 2 层索引）”**；**MFlashKV 负责“放哪（4 KiB 对齐下沉 SSD）+ 提前搬（异步预取藏 I/O 延迟）”**。块稀疏不是永久丢弃上下文，而是每个 token/每层通过常驻 HBM 的轻量块索引动态翻目录、只算最相关的 Top-K 块。

---

## 3. RoPE 与解耦/局部 RoPE（面试高频杀手锏）

- **基础性质（Day 5 `rope_lab.py`）**：对 $q_m, k_n$ 施加正交旋转矩阵 $R_m, R_n$，由 $R_m^\top R_n = R_{n-m}$ 使内积仅依赖相对距离 $n-m$，且天然兼容 KV Cache；长上下文靠调大 `rope_theta`（如 Qwen3 `1e6`）或 NTK/YaRN 分频缩放外推。
- **为什么 MLA 必须用 Decoupled RoPE？**
  - 无 RoPE 时，MLA 可通过矩阵吸收把升维矩阵 $W^{UK}$ 离线合并进 $W^Q$：$h_m^\top ((W^Q)^\top W^{UK}) c_n^{KV}$，避免推理时展开历史 $c_n^{KV}$；
  - 若全维度加 RoPE，点积变为 $h_m^\top (W^Q)^\top (R_m^\top R_n) W^{UK} c_n^{KV}$——**矩阵乘法不满足交换律**且 $R_{n-m}$ 依赖位置 $n$，$W^{UK}$ 无法跨过旋转矩阵向左合并！
  - 解法：拆成**无 RoPE 内容段（完美矩阵吸收）+ 独立小段 RoPE 位置段**相加。
- **为什么 MSA2 只对部分维度做 RoPE（Partial RoPE）？**
  - MSA2 的 Key 与 Value 共享同一个 256 维向量；若全维度乘位置旋转 $R_n$，当它充当 **Value** 传递语义给下一层时会被绝对位置严重旋转污染。只对部分维度施加 RoPE 即可兼顾“Key 感知位置”与“Value 保留干净语义”。

---

## 4. 超稀疏 MoE（MiniMax M4：2.74T 总参 / 66B 激活）

- **结构**：68 层 = **前 4 层 Dense + 后 64 层 MoE**（`hidden_size=7168`）；每层 MoE 含 **384 路由专家（Top-4）+ 1 常驻共享专家**，激活比仅 **2.4%**。
- **设计要点**：
  1. **前 4 层 Dense**：浅层学通用词法特征，路由收益低且易坍缩；
  2. **384 选 4 细粒度 + 1 Shared Expert**：组合空间 $\binom{384}{4}\approx 9\times 10^8$ 极大提升知识容量与专精度；Shared Expert 收走公共常识防专家间参数冗余；
  3. **负载均衡（防 Routing Collapse）**：传统 Aux Loss 会与语言建模主 Loss 抢梯度；前沿 **Auxiliary-Loss-Free** 用不反传梯度的动态偏置 $b_i$ 调节路由分数（过载减、欠载加），均衡负载而不污染梯度；
  4. **工程瓶颈**：
     - **训练**：总参显存巨大（需 EP 专家并行切分）+ 热点负载不均（木桶效应）+ 跨机 **All-to-All 通信**（需计算/通信重叠如 DualPipe）；
     - **Decode 推理**：跨卡 All-to-All 通信延迟 + **小 Batch 下 HBM 显存带宽墙**（一个 batch 多请求几乎激活全部专家，算术强度极低 → 需 FP8 量化 + PD 分离 + 攒大 Batch）。

---

## 5. 面试 60 秒自测定稿口径

1. **Q：1M 上下文为什么只靠 FlashAttention + GQA 扛不住？MSA2 + MFlashKV 怎么解？**
   > FlashAttention 只把注意力中间矩阵显存从 $O(N^2)$ 降到 $O(N)$，解决不了 Decode 累积的 KV Cache；GQA 也只是按比例压缩，到 1M 上下文加多轨迹并发依然爆 HBM（就像我在 24G 卡上跑 Qwen3-1.7B `40960` 直接 OOM）。MiniMax M4 从算法与存储两层协同突破：算法层 **MSA2** 让 128 个 Q 头共享 1 个 $K=V$ 合体向量（单 token fp8 仅 17 KiB，比 1.7B 小模型还小 6 倍），并用 16-token 块稀疏每步动态只算 Top-K 块；存储层 **MFlashKV** 利用 `16×256×1B = 4 KiB` 精准对齐 SSD 物理页零读放大卸载冷块，并借 MSA2 **提前 2 层的 Lookahead 索引预测**做异步预取，把 SSD I/O 延迟隐藏在前两层计算里。
2. **Q：MLA 和 MSA2 为什么都不对全维度做 RoPE？**
   > 两者原因不同但都是结构约束所致：**MLA** 为了在推理时把升维矩阵 $W^{UK}$ 吸收进 $W^Q$ 以避免展开全部历史潜向量 $c_n^{KV}$，如果全维度加 RoPE，位置旋转矩阵 $R_m^\top R_n$ 会夹在中间且矩阵乘法不满足交换律，导致无法吸收，所以拆出独立小段做 Decoupled RoPE；**MSA2** 则是因为 $K$ 和 $V$ 共享同一个向量，若全维度施加 RoPE 会让 $V$ 被位置旋转污染语义，因此只对部分维度做 Partial RoPE。
3. **Q：超稀疏 MoE（2.74T/66B）的收益与训练/部署瓶颈？**
   > 收益是用 2.4% 的激活算力换取万亿级参数容量，384 选 4 的细粒度组合 + 1 个共享专家兼顾专精度与去冗余。训练最大瓶颈是总参显存（需 EP 切分）、Routing Collapse 负载不均（靠 Auxiliary-Loss-Free 动态偏置缓解）以及跨卡 All-to-All 通信；Decode 推理最大瓶颈是跨卡通信延迟和小 Batch 下的 HBM 权重搬运带宽墙（靠 FP8、PD 分离和攒大 Batch 缓解）。
