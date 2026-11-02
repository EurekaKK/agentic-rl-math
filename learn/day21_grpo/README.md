# Day 21：GRPO 的组内 advantage 和 KL 项

阅读材料：**DeepSeekMath**，arXiv:2402.03300，第 4.1 节。

| 位置 | 内容 | 要看懂什么 |
|---|---|---|
| 4.1.1 公式 (1) | PPO 的目标 | ratio 裁剪、advantage 来自 GAE + critic |
| 4.1.1 公式 (2) | PPO 的 KL 罚项 | 为什么加在 reward 上、为什么需要参考模型 |
| 4.1.1 公式 (3) | GRPO 的目标 | 组内归一化 + KL 直接进 loss |
| 4.1.1 公式 (4) | k3 KL 估计量 | 为什么一定非负 |
| 4.1.2 | outcome supervision 的 advantage | `Â_i,t = (r_i − mean(r)) / std(r)`，广播到整条输出 |
| Figure 4 | PPO vs GRPO | critic 被组均值替代 |
| Algorithm 1 | 迭代 GRPO | reference 每个 iteration 重置；组内采样 G 条 |

## 今天要自己推的五件事

1. **PPO 的 advantage 从哪来**，为什么在 LLM 上训 critic 又贵又难（提示：reward 只在最后一个 token）。
2. **减组均值为什么能降方差**：baseline 的作用，以及它为什么可以“随便取”，只要和动作无关。
3. **除标准差干什么**：不同题难度不同，reward 的尺度差很多；如果不除，会发生什么？（想想 8 条全对/全错时 advantage 是多少）
4. **KL 为什么放进 loss**：论文说“避免复杂化 advantage 的计算”，具体是什么意思？和 Eq (2) 的写法比，梯度上有什么区别？
5. **k1 和 k3 两个 KL 估计量**：k1（`log π_θ − log π_ref`）无偏但单样本可以为负；k3（Eq. 4）为什么一定非负？

## 代码练习

`grpo_math.py` 里留了四个空，实现后删掉 `tests/test_grpo_math.py` 顶部的 `pytestmark`：

```bash
.venv/bin/python -m pytest tests/test_grpo_math.py -v   # 改了 skip 之后
.venv/bin/python learn/day21_grpo/grpo_math.py          # 打印示例
```

四个空分别是：组内 advantage、k1、k3、把 outcome reward 广播成 token 级 advantage
（最后这个是 Day 23 接 verl loss mask 的前置）。

## 写进面试答案的三句话（自己填）

- PPO 和 GRPO 的差别：____
- GRPO 的 baseline 为什么不需要额外模型：____
- DPO 和它们的根本区别（在线/离线、显式 reward）：____
