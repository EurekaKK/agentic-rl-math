# Day 16：答案抽取与判分

## 今天做了什么

实现 `src/agentic_rl/rewards/answer.py`，把“模型输出 -> 最终答案 -> 和标准答案比较”这条链路打通。测试从 skip 变成通过：

```text
41 passed, 4 skipped
```

4 个 skip 是 Day 18 的沙箱测试。

## 判分链路

```text
模型输出
  -> extract_last_boxed / extract_gsm8k_answer   抽最终答案
  -> normalize_answer                            归一化：LaTeX、逗号、百分号、单位
  -> equivalent                                  数值容差 / sympy 精确化简
  -> GradeResult(correct, pred, gold, ambiguous)
```

对应函数：

| 函数 | 作用 |
|---|---|
| `extract_last_boxed` | 取最后一个 `\boxed{...}`，支持嵌套花括号 |
| `extract_gsm8k_answer` | 优先 `####`，其次 `\boxed`，最后兜底最后一行数字 |
| `normalize_answer` | 去 `$`、千分位、`\frac`/`\sqrt`、百分号、单位，标记 number/expression/none |
| `equivalent` | 先字符串，再普通数字容差，最后 sympy 化简 |
| `grade` | 按 GSM8K / MATH 选抽取器，处理多答案歧义 |

## 定的几条规则

1. **多个 `\boxed` 取最后一个。**  
   模型经常先写一个中间结果，最后再写最终答案；最后一个是它的“最终回答”。

2. **多个不同的最终答案判错。**  
   比如 `\boxed{5} or \boxed{6}`，即使 gold 是 6 也不给分。理由是：模型自己都没确定，奖励它会鼓励“多写几个答案碰运气”。`GradeResult.ambiguous` 会记下来，方便后面分析。

3. **普通数字用容差，符号表达式用精确化简。**  
   `1/2` 和 `0.5` 相等；`\sqrt{2}` 和 `2^{1/2}` 相等；但 `\sqrt{2}` 和 `1.414` **不相等**。前者是精确值，后者是近似值，不能混。

4. **sympy 不能直接 `sympify` 模型输出。**  
   `sympify` 会执行输入里的表达式。这里先用字符白名单和标识符白名单过滤，再 `parse_expr`，避免模型输出里带 `__import__` 之类的东西。reward function 跑在训练进程里，这个边界必须有。

5. **格式奖励不混进正确性。**  
   没写 `\boxed{}` 但答案对，Day 16 仍然判对；格式分在 Day 23 的 `format_reward` 里单独给，权重很小。这样正确性和格式解耦，方便做消融。

## 几个例子

```python
grade(r"\boxed{18}", "18")                       # correct=True
grade(r"\boxed{\frac{1}{2}}", "0.5", "math")     # correct=True
grade(r"\boxed{5} or \boxed{6}", "6", "math")    # ambiguous=True, correct=False
grade("The answer is 18 apples", "18")           # correct=True
grade("I don't know", "18")                      # pred.kind="none", correct=False
```

## 面试可以怎么讲

- **为什么用规则判分，不训 reward model？**  
  数学题有可验证的最终答案，规则判分可复现、成本低、不会被 reward model 的漏洞带偏。这是 RLVR 和经典 RLHF 的核心区别。

- **为什么 `\sqrt{2}` 和 `1.414` 不判等？**  
  容差只用于普通小数；含根号/变量时走 sympy 精确化简。否则模型输出近似值也能拿奖励，判分太松。

- **为什么多个答案判错？**  
  避免“多写几个答案碰运气”的 reward hacking；面试里可以接 Day 34 的工具调用奖励消融一起讲。

- **怎么防 sympy 执行代码？**  
  白名单字符 + 标识符限制 + 受限 `global_dict`/`local_dict`，不直接 `sympify` 原始模型输出。

## 明天要补的

- Day 17：评测脚本，vLLM 批量生成 + 判分 + 统计；本地先用几条现成回答跑通判分和统计。
- Day 23：把 `grade` 接成 verl 的 reward function，再加格式奖励。
- 后面看失败案例时，关注 `ambiguous=True`、`kind="none"` 和“兜底最后数字”这三类，判断是不是判分器的问题。
