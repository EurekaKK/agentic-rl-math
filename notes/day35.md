# Day 35：DAPO 精读（只读 §2.3、§2.4、§3.1–3.5）与对自己项目的映射

日期：2026-11-20（周五）。目标不是读完论文，是**能背出四招 + 在本项目里找到对应开关 + 判断哪几招该抄**。

论文：[DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)（arXiv 2503.14476，v2 2025-05-20）
代码：[BytedTsinghua-SIA/DAPO](https://github.com/BytedTsinghua-SIA/DAPO)｜项目页：[dapo-sia.github.io](https://dapo-sia.github.io/)

## 0. 一句话

DAPO 用 **Qwen2.5-32B base 在 AIME 2024 打到 50 分**，训练步数只有 DeepSeek-R1-Zero-Qwen-32B 的 **50%**。它解决的不是"奖励怎么设计"，而是**"长 CoT 的 RL 为什么会塌"**——正好对着我 Day 24 那个熵 0.165 → 0.045 的病。

## 1. 四招：问题 → 做法 → 我这边对应什么

### §3.1 Clip-Higher（抬高天花板）

- **问题**：naive PPO/GRPO 训练早期**熵塌缩**，同组采样高度雷同 → 探索消失，策略过早确定。
- **机制**：PPO 的 importance ratio 裁剪上下界**解耦**。下界保持 0.2，上界单独放宽。理由很物理：把一个概率 0.01 的「探索 token」抬起来，比把一个 0.9 的「利用 token」再抬高难得多——对称裁剪（1±0.2）对前者几乎是死的（0.01×1.2 = 0.012，绝对增量微乎其微）。
- **我这边**：`third_party/verl-read/verl_trainer_ppo_core_algos.py:1321-1329` 读 `config.clip_ratio_low/high`；我的启动脚本没设，所以是默认对称 0.2/0.2（`generated_ppo.yaml:86-87`）。
- **动作**：Day 34 消融那组可以顺带开 `clip_ratio_high`，和 Day 25 用 `kl_coef=0.01` 托熵的做法形成对照——两条都是防熵塌，一条改裁剪、一条改正则。

### §3.2 Dynamic Sampling（动态采样）

- **问题**：同一 prompt 的 G 条 rollout **全对或全错** → 组内 advantage 恒 0 → 这组白算；而且这种组随训练越来越多，等于有效 batch 一直缩水，梯度方差变大。
- **做法**：过滤掉 acc=0 / acc=1 的组，继续采样直到 batch 填满。
- **我这边**：`generated_ppo.yaml:863-868` 有 `filter_groups`（`enable/metric/max_num_gen_batches/max_inflight_gen_batches`），默认 `enable: false`。**但这是本地源码转储，不是装着的那个版本**——本地 `.venv` 里没有 `verl`，键名要在 GPU 机上核对（见 §4 清单第 2 条）。
- **为什么对我特别重要**：带工具训练 step140 的 reward 只有 0.26，二值奖励下这意味着大量组全错；冷挂工具（阶段 3.5 的 S2）还会多一层"格式全崩"的全零组。**不开这个，S2 的机时会烧在零梯度 batch 上。**

### §3.3 Token-Level Policy Gradient Loss（token 级聚合）

- **问题**：按「序列内平均 → 序列间平均」聚合，长序列里每个 token 的权重被稀释；而长序列恰恰是最需要学的（探索、自我修正、报错后重试）。
- **做法**：loss 在 token 维度聚合，所有 token 等权。
- **我这边**：`loss_agg_mode=token-mean` **已经是这个口径**，Day 31 还在 `learn/day31_loss_agg/` 里手算过四种聚合方式的差异。
- **定位**：这条**不是新知识，是我已经实现的部分**。面试时应当说"我复现的是 DAPO 里的 token-level loss 那一招"，而不是当成自己发明的。

### §3.4 Overlong Reward Shaping（超长软惩罚）

- **问题**：撞长度上限的样本，直接给 0 分或屏蔽 loss 都会引入噪声——它的推理**可能本来是对的**，只是话没说完。
- **做法**：软惩罚。长度接近上限时按比例扣分，真正撞满才扣最多。
- **我这边**：MATH-500 step140 有 **35 条单轮截断（7%）+ 20 条轮数打满（8%）**，合计 55/238 的错题是纯预算损耗。
- **动作**：先修口径再谈奖励。我现在**评测端单轮上限 1024 < 训练端 3072**（`src/agentic_rl/config.py:MAX_RESPONSE_TOKENS`），等于自己在制造截断——先跑一组 `--max-tokens 2048` 复核，再决定要不要奖励侧软惩罚。

## 2. 两个容易漏、但面试爱问的点

### §2.3 把 KL 项直接去掉

DAPO **不用 KL 正则**（信任域全靠 clip）。我这边是 `kl_loss_coef=0.01`、`kl_loss_type=low_var_kl`。

被问"为什么 DAPO 不要 KL"的标准答案：clip 本身已经约束了策略更新幅度；长 CoT 场景下 KL 会压制必要的行为改变（比如从"不用工具"切到"用工具"这种大跨度变化）。
但**我的场景不同**：1.7B 小模型 + 140 步短训练，KL 是护栏，Day 25 实测 `kl_coef=0.01` 把熵从 0.045 托住、GSM8K 还 +0.7 点。**能讲清"场景不同、结论不同"才是加分答案**，照背论文反而扣分。

### §2.4 + §3.5 规则化奖励与数据变换

他们用规则奖励（答案对错 + 格式），并把答案统一成整数、强制 `\boxed{}`，理由和我 Day 23 的 `1.0×acc + 0.1×fmt` 一样：**格式必须足够简单，否则模型会去 hack 格式而不是解题**。这也解释了为什么我的格式分只能给 0.1。

## 3. 只花 40 分钟的读法

- 看：§3 四个小标题下的**第一段** + 熵/准确率随步数变化的那张图 + §2.3 的两段
- 不看：§4 实验表格、§5 相关工作（对本项目的决策价值为零）
- 背：§5 的三句口径

## 4. 今天的三条核对清单（开卡 5 分钟能做完）

1. **clip 上下界的真实默认值**（2026-11-20 已在 Colab 的 verl 0.9.1 上核实）
   `/content/verl/verl/trainer/config/_generated_ppo_*.yaml` 全是 `clip_ratio_low: 0.2` / `clip_ratio_high: 0.2` → **默认对称，没开 clip-higher**。
2. **`filter_groups` 存在，键名与语义**（同上核实）
   `/content/verl/verl/trainer/config/algorithm.py:43` 的 `FilterGroupsConfig`：`enable=False`、`metric=None`、`max_num_gen_batches=0`、`max_inflight_gen_batches=1`。
   其中 **`max_num_gen_batches` 的注释是 "Non-positive values mean no upper limit"** —— 即 0 = 不限次数，与猜测一致。
   开启方式：`algorithm.filter_groups.enable=true algorithm.filter_groups.metric=reward`
3. **评测端 1024 vs 训练端 3072**
   `grep -n "MAX_RESPONSE_TOKENS" src/agentic_rl/config.py` → 1024。跑一组 `--max-tokens 2048` 复核 MATH-500，看那 35 条截断能救回多少

## 5. 面试口径（背这三句）

> GRPO 在长 CoT 上会熵塌缩、组内全对导致零梯度；DAPO 用 clip-higher 放宽上界保探索、动态采样过滤零梯度组、token-level loss 让长序列不被稀释、超长软惩罚替代硬截断。我们复现了 token-mean 与动态采样的等价配置；1.7B 上主要瓶颈是**分布切换**而不是算法本身。

## 6. 存疑 / 未核实（别当结论用）

- **clip 上界的确切数值**：论文没抓到原文数字（HTML 抓取被截断）。已核实的是**装着的 verl 默认 0.2/0.2（对称）**，即我们确实没开这一招；DAPO 自己的 ε_high 具体值仍待核。
- ~~`filter_groups` 是否属于 verl v0.9.1~~ → **已核实存在**，见 §4 第 2 条。
- **DAPO 用的是"去掉 KL"，我保留 KL**：两边都跑通了，但这不代表我的设置对小模型更优——只是当前证据下更稳，属于待验证的口径差异。

## 7. 今天算学完的标准

- [ ] 能不看笔记说出四招各自解决什么问题（不说做法）
- [ ] 能说出我这边哪一招已经实现了（token-level loss）、哪一招还没开（dynamic sampling）、哪一招要改口径才能用（overlong）
- [ ] 三条核对清单在 GPU 机上跑完并回填本节
