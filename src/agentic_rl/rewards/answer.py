"""答案抽取与等价判定。

奖励函数的核心：模型输出 -> 抽取最终答案 -> 和标准答案比较。
这里全部用规则，不依赖 LLM 判分，保证 reward 可复现、不会被 reward hacking。

设计上的几个约定：

- 多个 ``\\boxed``：取最后一个；如果多个 box 的值不同，认为答案有歧义，判错。
- 没有 ``\\boxed``：GSM8K 先从 ``####`` 取，再兜底最后一个数字；MATH 先取 box，
  再兜底最后一个数字。格式奖励在 Day 23 单独做，不在这里混进正确性。
- 数值比较：普通数字/分数用浮点容差；含 ``sqrt``、``pi``、变量等符号时用 sympy
  精确化简，避免把 ``\\sqrt{2}`` 和 ``1.414`` 判成相等。
- 安全：sympy 只解析白名单字符和受限标识符，不能直接 ``sympify`` 模型输出。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Literal

import sympy
from sympy.parsing.sympy_parser import (
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

AnswerKind = Literal["number", "expression", "none"]

_SAFE_CHARS = re.compile(r"^[0-9A-Za-z_+\-*/^()., ]+$")
_ALLOWED_NAMES = {
    "sqrt",
    "pi",
    "E",
    "oo",
    "alpha",
    "beta",
    "gamma",
    "theta",
    "lambda",
    "mu",
    "sigma",
}
_TRANSFORMS = standard_transformations + (implicit_multiplication_application,)
_GLOBAL_DICT = {
    "Symbol": sympy.Symbol,
    "Integer": sympy.Integer,
    "Float": sympy.Float,
    "Rational": sympy.Rational,
}
_LOCAL_DICT = {
    "sqrt": sympy.sqrt,
    "pi": sympy.pi,
    "E": sympy.E,
    "oo": sympy.oo,
}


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
    ambiguous: bool = False


def _find_matching_brace(text: str, open_idx: int) -> int | None:
    """返回和 ``text[open_idx]`` 配对的右花括号下标；没有则返回 None。

    跳过 ``\\{``、``\\}`` 这种转义花括号，避免把 LaTeX 集合写错。
    """
    depth = 0
    for i in range(open_idx, len(text)):
        char = text[i]
        if char not in "{}":
            continue
        if i > 0 and text[i - 1] == "\\":
            continue
        if char == "{":
            depth += 1
        else:
            depth -= 1
            if depth == 0:
                return i
    return None


def _read_group_or_char(text: str, pos: int) -> tuple[str | None, int]:
    """读取一个 ``{...}`` 组，或者单个字符（兼容 ``\\frac12`` 这种简写）。"""
    if pos >= len(text):
        return None, pos
    if text[pos] == "{":
        end = _find_matching_brace(text, pos)
        if end is None:
            return None, pos
        return text[pos + 1 : end], end + 1
    return text[pos], pos + 1


def _all_boxed(text: str) -> list[str]:
    """返回所有合法的 ``\\boxed{...}`` 内容，按出现顺序。"""
    if not text:
        return []
    values: list[str] = []
    for match in re.finditer(r"\\boxed\s*", text):
        open_idx = match.end()
        if open_idx >= len(text) or text[open_idx] != "{":
            continue
        close_idx = _find_matching_brace(text, open_idx)
        if close_idx is None:
            continue
        content = text[open_idx + 1 : close_idx].strip()
        if content:
            values.append(content)
    return values


def extract_last_boxed(text: str) -> str | None:
    r"""取最后一个 ``\boxed{...}`` 的内容，支持嵌套花括号。

    例：``r"so \boxed{\frac{1}{2}}"`` -> ``r"\frac{1}{2}"``。
    """
    values = _all_boxed(text)
    return values[-1] if values else None


def extract_gsm8k_answer(text: str) -> str | None:
    """从 GSM8K 风格的文本里抽取最终答案。

    优先级：
    1. 最后一个 ``####`` 后面的内容；
    2. 最后一个 ``\\boxed{}``；
    3. 最后一行里的最后一个数字。
    """
    if not text:
        return None

    marker = text.rfind("####")
    if marker != -1:
        tail = text[marker + 4 :].strip()
        if tail:
            # 标准答案通常只有一行；多行时取第一行，避免把后续解释带进来。
            return tail.splitlines()[0].strip()

    boxed = extract_last_boxed(text)
    if boxed is not None:
        return boxed

    for line in reversed([line.strip() for line in text.splitlines() if line.strip()]):
        numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?", line)
        if numbers:
            return numbers[-1]
    return None


def _replace_frac(text: str) -> str:
    """把 ``\\frac{a}{b}`` / ``\\dfrac`` / ``\\tfrac`` 转成 ``((a)/(b))``。

    同时兼容 ``\\frac12``、``\\frac1{2}`` 这种省略花括号的写法。
    """
    out: list[str] = []
    i = 0
    while i < len(text):
        command_len = 0
        for command in (r"\dfrac", r"\tfrac", r"\frac"):
            if text.startswith(command, i):
                command_len = len(command)
                break
        if command_len:
            j = i + command_len
            while j < len(text) and text[j].isspace():
                j += 1
            num, j = _read_group_or_char(text, j)
            if num is not None:
                while j < len(text) and text[j].isspace():
                    j += 1
                den, k = _read_group_or_char(text, j)
                if den is not None:
                    out.append(
                        f"(({_replace_frac(num)})/({_replace_frac(den)}))"
                    )
                    i = k
                    continue
        out.append(text[i])
        i += 1
    return "".join(out)


def _replace_sqrt(text: str) -> str:
    """把 ``\\sqrt{a}`` / ``\\sqrt[n]{a}`` 转成 ``sqrt(a)`` / ``(a)**(1/n)``。"""
    out: list[str] = []
    i = 0
    while i < len(text):
        if text.startswith(r"\sqrt", i):
            j = i + len(r"\sqrt")
            root: str | None = None
            if j < len(text) and text[j] == "[":
                root_end = text.find("]", j)
                if root_end != -1:
                    root = text[j + 1 : root_end]
                    j = root_end + 1
            while j < len(text) and text[j].isspace():
                j += 1
            body, body_end = _read_group_or_char(text, j)
            if body is not None:
                body = _replace_sqrt(_replace_frac(body))
                if root:
                    out.append(f"(({body})**(1/({root})))")
                else:
                    out.append(f"sqrt({body})")
                i = body_end
                continue
        out.append(text[i])
        i += 1
    return "".join(out)


def _canonicalize(text: str) -> str:
    """把答案转成便于比较的规范字符串。"""
    text = text.strip()

    # 如果本身带 boxed，先取 box 里的内容（gold 也可能是 \boxed{...}）。
    if re.search(r"\\boxed", text):
        boxed = extract_last_boxed(text)
        if boxed is None:
            return ""
        text = boxed

    text = text.replace("$", "")
    text = text.replace(r"\left", "").replace(r"\right", "")
    # 千分位写法：`1{,}234{,}567` / `1,234,567` / `1\,234`。老师模型很爱这么写，
    # 不先去掉就会变成 `1(,)234` 判错（2026-11-29 用 deepseek 合成轨迹时实测）。
    text = re.sub(r"\{,\}", "", text)
    text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
    for command in (r"\,", r"\!", r"\;", r"\ "):
        text = text.replace(command, "")

    # \text{...} / \mathrm{...} 这类包装只保留里面的内容。
    text = re.sub(
        r"\\(?:text|mathrm|mathbf|mathit)\{([^{}]*)\}", r"\1", text
    )

    text = text.replace(r"\%", "/100").replace("%", "/100")
    text = _replace_frac(text)
    text = _replace_sqrt(text)

    text = text.replace(r"\cdot", "*").replace(r"\times", "*")
    text = text.replace(r"\div", "/")
    text = text.replace(r"\pi", "pi").replace(r"\infty", "oo")
    text = text.replace(r"\{", "{").replace(r"\}", "}")
    text = text.replace("{", "(").replace("}", ")")
    text = re.sub(r"(?<!\*)\^(?!\*)", "**", text)

    # \boxed{x = 3} / \boxed{x=3}：最终答案是右边那个值。
    assignment = re.fullmatch(
        r"([A-Za-z](?:_[A-Za-z0-9]+)?)\s*=\s*(.+)", text
    )
    if assignment:
        text = assignment.group(2)

    # 千分位：1,000 -> 1000
    text = re.sub(r"(?<=\d),(?=\d)", "", text)

    # 纯数字后面跟单位：18 apples -> 18。单位至少两个字母，避免把 2x 当成 2。
    text = text.strip()
    unit_match = re.fullmatch(r"([+-]?\d[\d,]*(?:\.\d+)?)\s*[A-Za-z]{2,}", text)
    if unit_match:
        text = unit_match.group(1)

    return text.strip().strip(".").strip()


def _safe_parse(text: str) -> sympy.Expr | None:
    """在受限命名空间里解析表达式；失败返回 None。"""
    if not text or len(text) > 200 or not _SAFE_CHARS.match(text):
        return None

    names = set(re.findall(r"[A-Za-z_]+", text))
    for name in names:
        if name not in _ALLOWED_NAMES and len(name) > 1:
            return None

    try:
        expr = parse_expr(
            text,
            local_dict=_LOCAL_DICT,
            global_dict=_GLOBAL_DICT,
            transformations=_TRANSFORMS,
        )
    except Exception:
        return None
    # ``parse_expr("1, 2")`` 会返回 sympy 的 Tuple（不是表达式），它没有 .is_number，
    # 后续比较会 AttributeError（Day 24 拒绝采样时踩到）。非 Expr 一律当解析失败。
    return expr if isinstance(expr, sympy.Expr) else None


def normalize_answer(text: str | None) -> ExtractedAnswer:
    """把答案字符串归一化成可比较的形式，并标记 number / expression / none。"""
    if text is None:
        return ExtractedAnswer(None, None, "none")

    normalized = _canonicalize(text)
    if not normalized:
        return ExtractedAnswer(text, None, "none")

    expr = _safe_parse(normalized)
    if expr is not None and expr.is_number and expr.is_real:
        kind: AnswerKind = "number"
    else:
        kind = "expression"
    return ExtractedAnswer(text, normalized, kind)


def _is_symbolic(text: str) -> bool:
    """含字母（sqrt/pi/变量等）时走 sympy 精确比较，不做浮点容差。"""
    return bool(re.search(r"[A-Za-z]", text))


def equivalent(pred: str | None, gold: str | None) -> bool:
    """判断两个答案是否等价。

    顺序：字符串相同 -> 普通数字用容差 -> 其余用 sympy 化简。
    """
    pred_answer = normalize_answer(pred)
    gold_answer = normalize_answer(gold)
    if pred_answer.normalized is None or gold_answer.normalized is None:
        return False
    if pred_answer.normalized == gold_answer.normalized:
        return True

    pred_expr = _safe_parse(pred_answer.normalized)
    gold_expr = _safe_parse(gold_answer.normalized)
    if pred_expr is None or gold_expr is None:
        return False

    if (
        pred_expr.is_number
        and gold_expr.is_number
        and not _is_symbolic(pred_answer.normalized)
        and not _is_symbolic(gold_answer.normalized)
    ):
        try:
            return math.isclose(
                float(pred_expr), float(gold_expr), rel_tol=1e-4, abs_tol=1e-8
            )
        except (TypeError, ValueError):
            return False

    try:
        return sympy.simplify(pred_expr - gold_expr) == 0
    except Exception:
        return False


def _is_ambiguous(response: str, dataset: Literal["gsm8k", "math"]) -> bool:
    """多个不同的最终答案视为歧义：宁可判错，也不奖励“蒙对”。"""
    if dataset == "math":
        values = _all_boxed(response)
    else:
        values = re.findall(r"####\s*([^\n]+)", response)
        if not values:
            values = _all_boxed(response)

    normalized = {normalize_answer(value).normalized for value in values}
    normalized.discard(None)
    return len(normalized) > 1


def grade(
    response: str,
    gold: str,
    dataset: Literal["gsm8k", "math"] = "gsm8k",
) -> GradeResult:
    """按数据集选择抽取器，返回是否答对。"""
    if dataset == "gsm8k":
        pred_raw = extract_gsm8k_answer(response)
    else:
        pred_raw = extract_last_boxed(response)
        if pred_raw is None:
            pred_raw = extract_gsm8k_answer(response)

    pred = normalize_answer(pred_raw)
    gold_answer = normalize_answer(gold)
    ambiguous = _is_ambiguous(response, dataset)
    correct = (
        not ambiguous
        and pred.normalized is not None
        and gold_answer.normalized is not None
        and equivalent(pred_raw, gold)
    )
    return GradeResult(
        correct=correct,
        pred=pred,
        gold=gold_answer,
        ambiguous=ambiguous,
    )
