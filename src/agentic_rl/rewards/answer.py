"""答案抽取与等价判定（Day 16 实现）。

奖励函数的核心：模型输出 -> 抽取最终答案 -> 和标准答案比较。
这里全部用规则，不依赖 LLM 判分，保证 reward 可复现、不会被 reward hacking。

Day 16 要覆盖的边界情况：

- ``\\boxed{42}``、``\\boxed { 42 }``、嵌套的 ``\\boxed{\\frac{1}{2}}``
- 一条回答里有多个 ``\\boxed``：取最后一个
- GSM8K 标准答案的 ``#### 18``，以及 ``1,000`` 这种千分位
- 数值等价：``18``、``18.0``、``$18``、``1/2``、``0.5``、``\\frac{1}{2}``
- 表达式等价：``\\sqrt{2}``、``2^{1/2}``、``x^2 + 2x + 1`` 与 ``(x+1)^2``
- 格式错误：没有答案、答案为空、有多个互相矛盾的答案
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

AnswerKind = Literal["number", "expression", "none"]


@dataclass(frozen=True)
class ExtractedAnswer:
    """抽取并归一化后的答案。

    ``raw`` 保留原始字符串，方便日志和案例分析；``normalized`` 用于比较。
    """

    raw: str | None
    normalized: str | None
    kind: AnswerKind


@dataclass(frozen=True)
class GradeResult:
    correct: bool
    pred: ExtractedAnswer
    gold: ExtractedAnswer


def extract_last_boxed(text: str) -> str | None:
    r"""取最后一个 ``\boxed{...}`` 的内容，支持嵌套花括号。

    例：``r"so \boxed{\frac{1}{2}}"`` -> ``r"\frac{1}{2}"``。

    实现提示：
    - 不能简单用正则 ``\\boxed\{(.*?)\}``，因为内容里可能有 ``\frac{1}{2}`` 这样的嵌套花括号；
    - 从每个 ``\boxed`` 的位置开始做括号计数，找到和它配对的 ``}``；
    - 允许 ``\boxed`` 和 ``{`` 之间有空格；
    - 没有闭合的 ``\boxed`` 视为无效。
    """
    raise NotImplementedError("Day 16：实现 extract_last_boxed")


def extract_gsm8k_answer(text: str) -> str | None:
    """从 GSM8K 风格的文本里抽取最终答案。

    优先级：
    1. 最后一个 ``####`` 后面的内容（标准答案和很多模型输出都用这个格式）；
    2. 最后一个 ``\\boxed{}``；
    3. 最后一行里的最后一个数字（兜底，可能误判，日志里要能看到）。
    """
    raise NotImplementedError("Day 16：实现 extract_gsm8k_answer")


def normalize_answer(text: str) -> ExtractedAnswer:
    r"""把答案字符串归一化成可比较的形式。

    要做的事：
    - 去掉首尾空白、``$``、``\``、``%`` 等包装；
    - 去掉千分位逗号，例如 ``1,000`` -> ``1000``；
    - 把 ``\frac{a}{b}``、``\dfrac{a}{b}`` 转成 ``a/b``；
    - 能解析成数字的标记为 ``number``；否则交给 sympy 的表达式比较，标记为 ``expression``；
    - 空字符串或只有标点，标记为 ``none``。
    """
    raise NotImplementedError("Day 16：实现 normalize_answer")


def equivalent(pred: str, gold: str) -> bool:
    r"""判断两个答案是否等价。

    比较顺序：
    1. 归一化后字符串完全相同；
    2. 都能转成 ``float``：用相对误差比较（注意 ``1/2`` 和 ``0.5``）；
    3. 用 sympy 化简差：``simplify(pred - gold) == 0``；
    4. 都不行则返回 False。

    安全提示：``sympy.sympify`` 会执行输入里的表达式，不能直接对任意模型输出调用。
    先做字符白名单（数字、字母、``+-*/^()``、``\frac``、``\sqrt`` 等），或者用
    ``sympy.parse_expr(..., transformations=...)`` 限制。Day 16 要把这个边界写进测试。
    """
    raise NotImplementedError("Day 16：实现 equivalent")


def grade(
    response: str,
    gold: str,
    dataset: Literal["gsm8k", "math"] = "gsm8k",
) -> GradeResult:
    """按数据集选择抽取器，返回是否答对。

    - ``gsm8k``：标准答案通常是纯数字，用 :func:`extract_gsm8k_answer`；
    - ``math``：标准答案在 ``\\boxed{}`` 里，用 :func:`extract_last_boxed`；
    - 抽取失败时返回 ``ExtractedAnswer(None, None, "none")``，``correct=False``。
    """
    raise NotImplementedError("Day 16：实现 grade")
