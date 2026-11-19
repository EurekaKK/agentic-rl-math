#!/usr/bin/env python3
"""冷启动 SFT 数据合成：把强模型的正确 CoT 改写成 ReAct 工具轨迹（Day 35 前置，阶段 3.5）。

**为什么需要它**

Day 33 的失败模式分析（`notes/day34.md`）说明：带工具 GRPO 的瓶颈不是「不会用工具」，
而是「挂上 ReAct 格式之后，原本会做的题反而做错了」——纯推理 CoT 78.2% / 纯推理 RL 83.2%，
换成 prompt ReAct 直接掉到 46.0%（零训练、零步数差）。所以冷启动 SFT 要教的**只是格式**，
不是数学：数学能力已经在强模型权重里了。

**做法（rule-based synthesis，ReTool 路线）**

1. 读强模型（如纯推理 GRPO 的 500 步 checkpoint）**答对的** CoT；
2. 用正则找出「值得外包」的算术片段——含除法、或 ≥2 个运算符、或有大数操作数；
3. 把这段替换成一次 `<tool_call>`，observation 用**真实沙箱执行**得到（不是编的）；
4. 其余推理文字一字不改，最终 `\\boxed{}` 答案必须仍然判对，否则丢弃这条；
5. 另按比例保留一批「全程不调工具」的正确轨迹当负样本——否则 SFT 会把
   「每题都调」刻进权重，正好加重 GSM8K 上那个病（74.5% 的题都在调，题内 DiD 显示停调 +13 点）。

**格式必须和 RL 时一致**（`third_party/verl-read/multiturn/tool_agent_loop.py:345,413`）：

- assistant 消息：``content`` 是工具调用**之前**的推理文字，``tool_calls`` 是 OpenAI function 格式；
- 工具消息：``{"role": "tool", "content": "<observation>..."}``。

写成 ``role: "user"`` 或把 ``<tool_call>`` 文本留在 content 里，都会让 SFT 与 RL 的
token 分布对不上——这是这个脚本存在的全部意义，测试里钉住了这两条。

用法（采样要在 GPU 机上，合成本身纯 CPU）::

    python scripts/synth_tool_traces.py \\
        --in /root/results/strong_cot.jsonl \\
        --out /root/data/processed/sft_tool_coldstart.jsonl \\
        --max-calls 2 --direct-ratio 0.3
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl.agent.parse import format_observation  # noqa: E402
from agentic_rl.prompts import REACT_TOOL_SYSTEM_PROMPT  # noqa: E402
from agentic_rl.rewards.answer import grade  # noqa: E402
from agentic_rl.sandbox.python_exec import ExecResult, run_python  # noqa: E402

Message = dict[str, object]
ExecuteFn = Callable[[str], ExecResult]

# 数字允许千分位逗号和小数；前面不能紧贴字母/数字/点（避免把 id、变量名切一半）
_NUM = r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?"
_OP = r"[+\-*/×÷]"
# 因子允许被括号包住：LaTeX 的 ``\frac{1}{2}`` 归一化后是 ``(1)/(2)``，
# 不带括号就无法把整个分式当成一个操作数。
_FACTOR = rf"\(?\s*{_NUM}\s*\)?"
_EXPR_RE = re.compile(rf"{_FACTOR}(?:\s*{_OP}\s*{_FACTOR})+")
_EQ_TAIL_RE = re.compile(rf"\s*=\s*{_NUM}")
_BOXED_RE = re.compile(r"\\boxed\{[^{}]*\}")


@dataclass(frozen=True)
class Candidate:
    """一段值得外包给工具的算术。"""

    start: int
    end: int
    expr: str
    code: str


def normalize_expr(expr: str) -> str:
    """把人类写法换成 Python：去掉千分位逗号，``×``/``÷`` 换成 ``*``/``/``。"""
    return expr.replace(",", "").replace("×", "*").replace("÷", "/")


def is_worthy(expr: str) -> bool:
    """够不够复杂到值得调一次工具。

    判据（任一成立）：含除号、≥2 个运算符、操作数有 ≥4 位整数。
    小算式的取舍：``2 + 2`` 这种留在正文里更自然，硬换成工具调用会让 SFT 数据
    充满「为了调而调」的示范——那正是 Day 34 消融要防的 reward hacking。
    """
    if "/" in expr or "÷" in expr:
        return True
    if len(re.findall(_OP, expr)) >= 2:
        return True
    for operand in re.findall(r"\d[\d,]*", expr):
        digits = operand.replace(",", "")
        if len(digits) >= 4:
            return True
    return False


def code_for(expr: str) -> str:
    """把算式包成一段可执行代码；整数结果打印成整型。

    ``print((1)/(2) * 48)`` 会打出 ``24.0``，而模型原文写的是 ``24``——observation 里
    多出的小数点会让模型学到一个假规律（"工具输出总是小数"）。这里统一压成 ``24``。
    """
    return "_v = {expr}\nprint(int(_v) if float(_v).is_integer() else _v)".format(expr=normalize_expr(expr))


def _inside_boxed(text: str, start: int, end: int) -> bool:
    """最终答案里的算术不要动——换掉它会让 ``\\boxed{}`` 变样，判分器直接判错。"""
    return any(m.start() <= start and end <= m.end() for m in _BOXED_RE.finditer(text))


# LaTeX 写法的归一化：GSM8K/MATH 的 CoT 大量用 ``\frac{1}{2} \times 48``，
# 直接拿原文跑正则只有 28% 覆盖（2026-11-19 实测 200 条）。所以在「扫描视图」上匹配，
# 再把坐标映射回原文，输出仍然是模型原本的写法。
_LATEX_SUBS: list[tuple[re.Pattern[str], Callable[[re.Match[str]], str]]] = [
    (re.compile(r"\\frac\s*\{([^{}]{1,20})\}\s*\{([^{}]{1,20})\}"), lambda m: f"({m.group(1)})/({m.group(2)})"),
    (re.compile(r"\\(?:times|cdot)\b"), lambda _m: "*"),
    (re.compile(r"\\div\b"), lambda _m: "/"),
    (re.compile(r"\\left|\\right|\\,|\\;|\\!|\\ "), lambda _m: ""),
]


def scan_view(text: str) -> tuple[str, list[int], list[int]]:
    """把 LaTeX 归一化成可正则匹配的文本，并给出到原文的坐标映射。

    返回 ``(scan_text, start_map, end_map)``：``scan_text[i]`` 来自原文
    ``[start_map[i], end_map[i])``。替换成多字符时整段都映射到被替换区间的边界，
    这样切出来的 span 仍然落在原文的完整记号上。
    """
    out: list[str] = []
    start_map: list[int] = []
    end_map: list[int] = []
    i = 0
    while i < len(text):
        for pattern, replace in _LATEX_SUBS:
            match = pattern.match(text, i)
            if match is None:
                continue
            replacement = replace(match)
            for _ in replacement:
                start_map.append(match.start())
                end_map.append(match.end())
            out.append(replacement)
            i = match.end()
            break
        else:
            out.append(text[i])
            start_map.append(i)
            end_map.append(i + 1)
            i += 1
    return "".join(out), start_map, end_map


def find_candidates(text: str, *, max_candidates: int | None = None) -> list[Candidate]:
    """按出现顺序找出可外包的算术片段，跳过最终答案里的那些。

    匹配在 :func:`scan_view` 的归一化文本上做，返回的 ``start``/``end`` 是**原文**坐标，
    所以正文被切开后仍然是模型自己写的那份文本。
    """
    scan, start_map, end_map = scan_view(text)
    found: list[Candidate] = []
    covered_until = 0
    for match in _EXPR_RE.finditer(scan):
        if match.start() < covered_until:
            continue
        raw = match.group()
        expr = raw.strip()
        if not is_worthy(expr):
            continue
        # _FACTOR 里的 \s* 会把首尾空格吃进来，坐标要收紧回真正的算式边界
        s = match.start() + (len(raw) - len(raw.lstrip()))
        e = match.start() + len(raw.rstrip())
        # 吃掉紧跟的「= 结果」，否则正文会剩下一个孤零零的等号
        tail = _EQ_TAIL_RE.match(scan, e)
        if tail:
            e = tail.end()
        orig_start, orig_end = start_map[s], end_map[e - 1]
        if _inside_boxed(text, orig_start, orig_end):
            continue
        found.append(
            Candidate(
                start=orig_start,
                end=orig_end,
                expr=expr,
                code=code_for(expr),
            )
        )
        covered_until = e
        if max_candidates is not None and len(found) >= max_candidates:
            break
    return found


def _observation(execute: ExecuteFn, code: str) -> str:
    return format_observation(execute(code))


def build_record(
    *,
    problem_id: str,
    question: str,
    cot: str,
    gold: str,
    dataset: str = "gsm8k",
    execute: ExecuteFn = run_python,
    max_calls: int = 2,
    mode: str = "tool",
) -> dict[str, object]:
    """把一条正确 CoT 改写成 SFT 记录。

    ``mode="tool"`` 造带工具调用的轨迹（正样本，教格式）；
    ``mode="direct"`` 原样保留纯 CoT（负样本，教「这题不用调工具」）。

    注意两条硬性质：

    - assistant 的 ``content`` **不含** ``<tool_call>`` 文本，调用放在 ``tool_calls`` 字段；
    - 工具回包是 ``role: "tool"``。

    这两条必须和 verl 的 ``ToolAgentLoop`` 一致，否则 SFT 的 token 分布和 RL 时对不上。
    """
    if mode not in {"tool", "direct"}:
        raise ValueError(f"未知 mode: {mode}")

    messages: list[Message] = [
        {"role": "system", "content": REACT_TOOL_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    if mode == "direct":
        messages.append({"role": "assistant", "content": cot.strip()})
        return _payload(problem_id, messages, gold, dataset, source="direct_cot", exprs=[])

    candidates = find_candidates(cot, max_candidates=max_calls)
    if not candidates:
        # 没有值得外包的算式：退回纯 CoT，别硬造一个假调用
        messages.append({"role": "assistant", "content": cot.strip()})
        return _payload(problem_id, messages, gold, dataset, source="direct_cot", exprs=[])

    cursor = 0
    exprs: list[str] = []
    for cand in candidates:
        head = cot[cursor : cand.start].strip() or "Let me compute that."
        observation = _observation(execute, cand.code)
        messages.append(
            {
                "role": "assistant",
                "content": head,
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "python",
                            "arguments": json.dumps({"code": cand.code}, ensure_ascii=False),
                        },
                    }
                ],
            }
        )
        messages.append({"role": "tool", "content": observation})
        exprs.append(cand.expr)
        cursor = cand.end

    tail = cot[cursor:].strip()
    messages.append({"role": "assistant", "content": tail or "Done."})
    return _payload(problem_id, messages, gold, dataset, source="synth_tool", exprs=exprs)


def _payload(
    problem_id: str,
    messages: list[Message],
    gold: str,
    dataset: str,
    *,
    source: str,
    exprs: Sequence[str],
) -> dict[str, object]:
    num_calls = sum(1 for m in messages if m.get("role") == "assistant" and m.get("tool_calls"))
    return {
        "problem_id": problem_id,
        "messages": messages,
        "gold": gold,
        "dataset": dataset,
        "source": source,
        "num_tool_calls": num_calls,
        "expressions": list(exprs),
    }


def final_answer_text(record: dict[str, object]) -> str:
    """取最后一条 assistant 消息的正文，用来复核答案有没有被改写坏。"""
    for message in reversed(record["messages"]):  # type: ignore[union-attr]
        if message.get("role") == "assistant":
            return str(message.get("content") or "")
    return ""


def verify_record(record: dict[str, object]) -> bool:
    """合成后最终答案必须仍然判对；改写若动了推理链，就在这一步被拦下来。"""
    return grade(final_answer_text(record), str(record["gold"]), str(record.get("dataset") or "gsm8k")).correct


def _read_rows(path: str | Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _question_of(row: dict[str, object]) -> str:
    """SFT 格式的记录没有顶层 ``question``，题目在 messages 的 user 那一轮里。"""
    value = row.get("question")
    if isinstance(value, str) and value.strip():
        return value
    messages = row.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if isinstance(message, dict) and message.get("role") == "user":
                return str(message.get("content") or "")
    return ""


def _cot_of(row: dict[str, object]) -> str:
    """兼容三种输入：``response``（评测明细）、``solution``、``messages`` 末条 assistant。"""
    for key in ("response", "solution", "cot"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
    messages = row.get("messages")
    if isinstance(messages, list):
        for message in reversed(messages):
            if isinstance(message, dict) and message.get("role") == "assistant":
                return str(message.get("content") or "")
    raise ValueError(f"这一行找不到 CoT 文本: {list(row)}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--in", dest="src", required=True, help="强模型的正确轨迹 jsonl")
    parser.add_argument("--out", required=True, help="输出的 SFT jsonl")
    parser.add_argument("--max-calls", type=int, default=2, help="单条轨迹最多几次工具调用")
    parser.add_argument("--direct-ratio", type=float, default=0.3, help="保留多少比例的「不调工具」负样本")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 条")
    return parser.parse_args(argv)


def synthesize(
    rows: Sequence[dict[str, object]],
    *,
    execute: ExecuteFn = run_python,
    max_calls: int = 2,
    direct_ratio: float = 0.3,
) -> tuple[list[dict[str, object]], dict[str, int]]:
    """批量合成；返回 (记录, 统计)。统计用来发现「数据被大量丢弃」这种沉默故障。"""
    records: list[dict[str, object]] = []
    stats = {"rows": 0, "synth_tool": 0, "direct_cot": 0, "dropped_wrong_answer": 0, "dropped_no_cot": 0}
    for index, row in enumerate(rows):
        stats["rows"] += 1
        try:
            cot = _cot_of(row)
        except ValueError:
            stats["dropped_no_cot"] += 1
            continue
        # 按下标等距抽样决定正/负样本，保证同一输入可复现
        stride = max(int(round(1 / direct_ratio)), 1) if direct_ratio > 0 else None
        mode = "direct" if stride is not None and index % stride == 0 else "tool"
        record = build_record(
            problem_id=str(row.get("problem_id") or row.get("id") or index),
            question=_question_of(row),
            cot=cot,
            gold=str(row.get("gold") or ""),
            dataset=str(row.get("dataset") or "gsm8k"),
            execute=execute,
            max_calls=max_calls,
            mode=mode,
        )
        if not verify_record(record):
            stats["dropped_wrong_answer"] += 1
            continue
        stats[str(record["source"])] += 1
        records.append(record)
    return records, stats


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    rows = _read_rows(args.src)
    if args.limit is not None:
        rows = rows[: args.limit]
    records, stats = synthesize(rows, max_calls=args.max_calls, direct_ratio=args.direct_ratio)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"写入 {out}：{len(records)} 条")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    if records and stats["synth_tool"] == 0:
        print("!! 一条工具轨迹都没造出来，检查输入是不是已经是 ReAct 格式", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
