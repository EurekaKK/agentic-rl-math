# 训练曲线怎么看（Day 24 上机前速查）

上机后 `trainer.logger=console`，每步会打印一组指标。名字以日志实际为准（`grep -oE "[a-z_]+/[a-z_]+: [0-9.]+"`），
下面是我们要盯的六个和判断方法。**区间是经验值，不是定律**，以自己曲线的相对变化为准。

## 1. `critic/score/mean`（reward）

| 现象 | 含义 | 动作 |
|---|---|---|
| 缓慢上升 | 正常学习 | 继续 |
| 一直 0.0 | reward 没接上（reward 函数路径、ground_truth、data_source） | 停，查 `custom_reward_function` 的日志 |
| 涨到 0.9+ 后不动 | 数据集太简单或过拟合 | 换难度更高的题，或看验证集 |
| 突然掉一半 | 学习率过大 / 数据批次异常 | 降 lr，回滚 checkpoint |

## 2. `response_length/mean`（回答长度）

| 现象 | 含义 | 动作 |
|---|---|---|
| 前 50 步上升后稳定 | 正常：模型学会展开推理 | 继续 |
| 持续单调上升 | 长度偏差（格式/kl 权重问题）或 reward hacking | 看 `truncated` 比例，考虑降格式权重 |
| 骤降到很短 | 模型学会只写答案，可能 reward hacking | 抽查轨迹 |

## 3. `actor/kl_loss`（KL，开了 use_kl_loss）

| 现象 | 含义 | 动作 |
|---|---|---|
| 在 0.001–0.05 量级小幅波动 | 正常 | 继续 |
| 持续攀升、不回落 | 模型偏离 reference 太快 | 提高 `kl_loss_coef`（0.001→0.01）或降 lr |
| 一直是 0 | KL 没算上（`use_kl_loss` 没生效） | 查配置 |

## 4. `actor/entropy`（策略熵）

| 现象 | 含义 | 动作 |
|---|---|---|
| 缓慢下降 | 正常：模型在收敛 | 继续 |
| 掉到 0 附近 | 过早收敛、多样性丢失 | 加熵正则或降 lr |
| 几乎不动 | 学习率太小 / 数据没难度 | 提 lr 或换数据 |

## 5. `actor/pg_clipfrac`（被 PPO 裁剪的比例）

| 现象 | 含义 | 动作 |
|---|---|---|
| < 0.2 | 正常 | 继续 |
| 持续 > 0.3 | 策略更新步子太大（lr 过大、mini-batch 太小） | 降 lr |

## 6. `actor/grad_norm`

| 现象 | 含义 | 动作 |
|---|---|---|
| 平稳波动 | 正常 | 继续 |
| 偶发尖峰后恢复 | 正常（个别样本） | 观察 |
| 出现 NaN / 一直爆 | 数值问题、lr 过大、reward 尺度失控 | 立即停，降 lr 或换 checkpoint |

## 另外两个要顺手看的

- **truncated 比例**：`finish_reason == length` 的占比。超过 10–20% 说明 `max_response_length=1024`
  不够用，模型的话没写完就被判错，reward 会被系统性低估。
- **`timing_s/step`**：每步耗时。比冒烟测出来的明显变慢（>1.5 倍）说明显存碎片或数据变长，
  要减少 batch 或清 cache。

## 一条命令看最近 20 步

```bash
grep -E "critic/score/mean|response_length/mean|actor/kl_loss|actor/entropy|actor/pg_clipfrac|actor/grad_norm" \
  /root/logs/grpo_train.log | tail -20
```

## 判断「这轮训练算不算成功」的三条底线

1. reward 明显高于 step 0 的基线（否则模型没学到东西）；
2. 长度没有失控（否则后面的评测全被截断，数字不可比）；
3. KL 和 grad_norm 没有发散（否则 checkpoint 不可用）。

三条都过，再去评测 checkpoint；有一条不过，先修再续跑，别急着花 GPU 时间。
