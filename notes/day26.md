# Day 26：拒绝采样脚本

目标：用基座模型对训练题多次采样，只保留答对的轨迹，做成 SFT 数据（Day 27 用）。

## 实现

| 文件 | 内容 |
|---|---|
| `src/agentic_rl/data/sft.py` | `rejection_sample(problems, render, generate, n, max_per_problem, drop_truncated, out_path)` |
| `scripts/build_sft_data.py` | 接 vLLM：读 verl parquet → 渲染 prompt → 每题采 n 条 → 过滤 → 写 jsonl |
| `tests/test_sft.py` | 4 个测试：只留答对、去重、每题上限、落盘格式 |

## 三个过滤条件

1. **答对**：错答案进 SFT 等于教模型写错误答案；
2. **没被截断**（`finish_reason != "length"`）：截断的轨迹结尾是半句话；
3. **同题去重**：n 条里答对的往往高度相似，重复多会让 SFT 过拟合到少量题。

## 结果

```text
GSM8K 2000 题 × 4 → 保留 3598 条（1.80 条/题）
MATH  1500 题 × 4 → 保留 2630 条（1.75 条/题）
合计 6228 条 → 转 parquet 后 6104 训练 + 124 验证
```

保留率 1.8/4 = 45%，说明 T=0.9 采样下每 4 条里约 2 条正确——这个数字是 Day 27 分析
“为什么 SFT 只涨 1 点”的关键输入：**采样得到的“老师分布”比 greedy 的自己还差**。

## 踩坑

`parse_expr("1, 2")` 返回的是 sympy 的 **Tuple** 而不是表达式，`tuple.is_number` 直接
`AttributeError`，整个采样进程崩掉。修法：`_safe_parse` 里非 `sympy.Expr` 一律返回 None，
并加了回归测试 `test_tuple_like_answer_does_not_crash`。
