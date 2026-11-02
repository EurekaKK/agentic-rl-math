# Day 21：GRPO 的组内 advantage 和 KL 项

阅读：DeepSeekMath（arXiv:2402.03300）4.1 节，公式 (1)–(4) + Algorithm 1。

## 今天做了什么

| 文件 | 作用 |
|---|---|
| `learn/day21_grpo/README.md` | 阅读清单（哪几个公式、看什么）+ 五个推导问题 |
| `learn/day21_grpo/grpo_math.py` | 四个练习函数：`group_advantage`、`k1_kl`、`k3_kl`、`token_advantages`，跑起来打印数值 |
| `tests/test_grpo_math.py` | 6 个性质测试（均值 0、标准差 1、全相同返回 0、k3 非负、k1 可为负、token 广播） |

```text
99 passed, 1 skipped
```

```text
rewards      : [1.0, 0.0, 1.0, 0.0]
advantages   : [1.0, -1.0, 1.0, -1.0]
token 级     : [[1.0, 1.0], [-1.0, -1.0, -1.0], [1.0], [-1.0, -1.0]]
```

## 五个问题（自己的话）

### 1. PPO 的 advantage 从哪来、为什么贵

`V(s_t)` 逐 token 输出 value，再和奖励一起做 GAE 得到 `A_t`。贵：critic 是和 policy
同规模的模型，显存和算力都要多一份。难：一条回答几千 token 只有最后拿到一个分数，
value model 没有逐 token 的监督，只能靠大量采样去估“从这里往后最终能拿多少分”；
critic 不准，误差直接进 advantage，更新方向就偏。

### 2. baseline 是什么、为什么可以“随便取”

baseline 是**和当前动作无关**的数 `b(q)`。减它不改变梯度期望：

```text
E_{o~π}[∇θ log π(o|q) · b(q)] = b(q) · ∇θ Σ_o π(o|q) = 0
```

GRPO 取同一道题一组输出的均值 `mean(r)`。它能降方差是因为 b 和 R 高度相关
（同题、同难度）：`Var(R−b) = Var(R) + Var(b) − 2Cov(R,b)`，协方差项把难度带来的
方差扣掉。细节：组均值**包含样本自己**，严格算下来梯度是 `(1 − 1/G)·PG`（G=8 缩水
12.5%），方向不变；要精确无偏得用 leave-one-out。

### 3. 为什么除标准差

不除的话，简单题一组 reward 挤在 0.9–1.0，advantage 很平；难题只有 1 条对，advantage
离散度大一个量级 → 梯度被少数难题主导。归一化后各组尺度一致，β 和学习率才能共用一套值。
另一个后果：**全对/全错的组 std=0 → advantage 全 0 → 不产生梯度**，等于白采样
（DAPO 后来用动态采样治这个）。

### 4. KL 为什么放进 loss 而不是 reward

PPO（Eq. 2）把逐 token 的 KL 塞进奖励：`r_t = r_φ − β·log(π_θ/π_ref)`。这样
advantage 也依赖当前 θ，value model 还得拟合被改过的奖励。

GRPO（Eq. 3）只让覆盖项吃 advantage，KL 是**单独的 loss 项**，在 clip 外面、不被
advantage 缩放：advantage=0 的轨迹仍然被 KL 拉着靠近参考模型。两者一个管“往哪优化”，
一个管“别走太远”。

### 5. k1 和 k3

| π_θ/π_ref | k1 = log ratio | r = 1/ratio | k3 = r − log r − 1 |
|---|---|---|---|
| 0.25 | −1.39 | 4.00 | 1.61 |
| 0.50 | −0.69 | 2.00 | 0.31 |
| 1.00 | 0 | 1.00 | 0 |
| 2.00 | 0.69 | 0.50 | 0.19 |

k1 在“从 π_θ 采样”的期望下等于 KL，但单个 token 可以为负，当逐 token 惩罚用时会
奖励“远离参考模型”。k3 用了 `log r ≤ r − 1`，所以恒非负（只有 r=1 时为 0），
永远是惩罚，方差也更小——verl 的 `kl_penalty="low_var_kl"` 就是它。

## 代码里踩的两个坑

1. **`Sequence` 不能做减法**：`(rewards - mean) / std` 在 list 上直接 TypeError，
   要用列表推导。函数签名写的是 `Sequence[float]`，不是 numpy 数组。
2. **`math.isclose(std, 0.0)` 判断不了“很小的 std”**：它默认 `abs_tol=0`，相对容差
   乘的是 `max(|a|,|b|)`，所以 `isclose(1e-17, 0)` 是 **False**。而全相等的一组的
   `pstdev` 可能是 `6.5e-18`（浮点误差），除法会放大成 1e16 量级。用 `std < 1e-12`
   或者显式给 `abs_tol`。

## 面试三句话（自己答的 + 修正）

- **PPO 和 GRPO 的差别**：GRPO 去掉了 critic——PPO 要用 critic 逐 token 估计 `V(s_t)` 再做
  GAE，GRPO 改用**同一道题 G 条采样的平均 reward** 当 baseline，advantage 就是组内归一化的
  终局 reward。裁剪的 ratio 目标、KL 正则都还在，只是 KL 从 reward 挪进了 loss。

- **GRPO 的 baseline 为什么不需要额外模型**：baseline 只要**和当前这个动作无关**（可以是题目、
  甚至同组其他采样），减掉它不改变梯度期望；组均值天然满足，又和 reward 同题强相关，方差降得多。
  注意别写成「和策略无关」——组均值就是从策略采样出来的，它只是不依赖**被求梯度的那个动作**。

- **DPO 和它们的根本区别**：DPO 是**离线**的——固定的 chosen/rejected 偏好对，训练时不再从
  当前策略采样；它把 KL 约束下最优策略的闭式解代回 reward，得到**隐式 reward**
  （`β·log(π_θ/π_ref)` 的差），所以训练时不需要 reward model（但仍有 β 和 reference model）。
  PPO/GRPO 是**在线**的：每一步从当前策略采样、用**显式 reward**（我们的项目里是规则判分，
  不是 reward model）打分，因此能探索偏好数据之外的行为。

## 明天

Day 22：读 verl 的 GSM8K GRPO 示例——数据格式、reward 函数接口、rollout 流程、
关键超参（组大小、学习率、KL 系数、最大长度）。重点对照今天推的公式：
verl 里 `adv_estimator=grpo` 对应的就是 `group_advantage`，`kl_penalty="low_var_kl"`
对应的就是 `k3_kl`。
