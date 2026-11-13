#!/usr/bin/env python3
"""查看 verl dump 出来的多轮 rollout 轨迹（Day 31 冒烟用）。

训练脚本里设 ``DUMP_DIR`` 后，verl 会把每一步的生成结果写成
``<DUMP_DIR>/<global_step>.jsonl``（字段：``input`` / ``output`` / ``gts`` /
``score`` / ``step``，reward 返回 dict 时还会有 ``acc`` / ``format``）。
这个脚本只读这些文件，不依赖 verl、不占 GPU。

    .venv/bin/python scripts/inspect_tool_rollout.py results/rollout_dumps
    .venv/bin/python scripts/inspect_tool_rollout.py results/rollout_dumps --show 3
    .venv/bin/python scripts/inspect_tool_rollout.py results/rollout_dumps --only-wrong --show 5

先看汇总：工具调用率是不是 0、平均轮数、acc；再用 ``--show`` 挑几条肉眼过一遍：
``<tool_call>`` 后面有没有 ``<tool_response>``、observation 有没有被第二轮 assistant 用上。

Day 32 要看的三个指标（ReTool §3.3 的做法）也在这里算：

- **执行成功率**：数 observation 头里的 ``exit_code=``（0 算成功，非 0 或 ``timed_out=True`` 算失败）；
- **首次调用位置**：首个 ``<tool_call>`` 的起点 / 全部输出字符数，越小说明越早开始用工具；
- **按 acc 分层**：把长度和执行成功率拆成「答对 / 答错」两组——只看总均值分不清「效率提升」
  和「提前放弃」（见 notes/day31.md §5.2.2）。

注意：这里数出来的 ``tool_calls`` 是**文本里**的 ``<tool_call>`` 个数，和训练日志里
``tool_calls`` 指标口径可能差一点（解析失败的那次调用也会被数到），够冒烟用。位置是**字符**
口径而不是 token 口径（dump 里没有 token 对齐信息），跨模型不可比、看自己的趋势够用。
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

TOOL_CALL_RE = re.compile(r"<tool_call>")
TOOL_RESPONSE_RE = re.compile(r"<tool_response>")
ASSISTANT_HEADER_RE = re.compile(r"<\|im_start\|>assistant")
LEGACY_ASSISTANT_RE = re.compile(r"^assistant$", re.MULTILINE)
# format_observation 的头：``python exit_code=0 duration=0.04s`` 或 ``python timed_out=True ...``
OBS_HEADER_RE = re.compile(r"python (?:exit_code=(-?\d+)|timed_out=True)")
TOOL_CALL_SPAN_RE = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="dump 目录或 .jsonl 文件")
    parser.add_argument("--show", type=int, default=0, help="打印前 N 条完整轨迹")
    parser.add_argument("--step", type=int, default=None, help="只看某个 global_step")
    parser.add_argument("--only-wrong", action="store_true", help="只看没答对的样本")
    parser.add_argument("--max-chars", type=int, default=3000, help="每条轨迹的 output 最多打印多少字符")
    return parser.parse_args()


def collect_files(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            files.extend(sorted(path.glob("*.jsonl"), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem))
        elif path.is_file():
            files.append(path)
        else:
            raise SystemExit(f"路径不存在: {path}")
    if not files:
        raise SystemExit("没有找到 .jsonl 文件")
    return files


def load_records(files: list[Path]) -> list[dict]:
    records: list[dict] = []
    for path in files:
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_no} 不是合法 JSON: {exc}") from exc
    return records


def count_tool_calls(output: str) -> int:
    return len(TOOL_CALL_RE.findall(output))


def count_assistant_turns(output: str) -> int:
    """output 里第二轮起的 assistant 头是显式的，第一轮的头已经在 prompt 里。"""
    headers = len(ASSISTANT_HEADER_RE.findall(output))
    if headers:
        return headers + 1
    return max(len(LEGACY_ASSISTANT_RE.findall(output)), 1)


def has_observation(output: str) -> bool:
    """有没有工具返回。verl 的 chat template 会包 ``<tool_response>``，我们的
    :func:`format_observation` 自带 ``<observation>``，两种都算。"""
    return (
        bool(TOOL_RESPONSE_RE.search(output))
        or "<observation>" in output
        or "\ntool\n" in output
    )


def tool_outcomes(output: str) -> list[bool]:
    """按出现顺序返回每次工具执行的成败（True 成功 / False 失败或超时）。

    只认 observation 头里的 ``exit_code=`` 和 ``timed_out=``；落在 ``<tool_call>`` 块里的
    同名文本（模型自己打印的字符串）不算，否则会把「模型说要跑什么」误当成执行结果。
    """
    spans = [match.span() for match in TOOL_CALL_SPAN_RE.finditer(output)]
    outcomes: list[bool] = []
    for match in OBS_HEADER_RE.finditer(output):
        if any(start <= match.start() < end for start, end in spans):
            continue
        outcomes.append(match.group(1) == "0")
    return outcomes


def success_counts(records: list[dict]) -> tuple[int, int]:
    """(成功执行次数, 总执行次数)。"""
    outcomes = [ok for record in records for ok in tool_outcomes(record.get("output", ""))]
    return sum(1 for ok in outcomes if ok), len(outcomes)


def trajectories_with_success(records: list[dict]) -> int:
    return sum(1 for record in records if any(tool_outcomes(record.get("output", ""))))


def first_call_position(output: str) -> float | None:
    """首个 ``<tool_call>`` 的相对位置（字符口径），没有调用返回 None。"""
    index = output.find("<tool_call>")
    if index < 0 or not output:
        return None
    return index / len(output)


def accuracy_of(record: dict) -> float | None:
    if "acc" in record and record["acc"] is not None:
        return float(record["acc"])
    score = record.get("score")
    if score is None:
        return None
    # 奖励是 1.0×答对 + 0.1×格式，所以 >=1 一定答对；没有 acc 字段时按这个近似。
    return 1.0 if float(score) >= 1.0 else 0.0


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def rate(numerator: int, denominator: int) -> str:
    if not denominator:
        return f"{numerator}/0"
    return f"{numerator}/{denominator} ({numerator / denominator:.1%})"


def positions_of(records: list[dict]) -> list[float]:
    return [
        value
        for record in records
        if (value := first_call_position(record.get("output", ""))) is not None
    ]


def print_summary(records: list[dict]) -> None:
    steps = sorted({record.get("step") for record in records if record.get("step") is not None})
    tool_calls = [count_tool_calls(record.get("output", "")) for record in records]
    turns = [count_assistant_turns(record.get("output", "")) for record in records]
    accs = [value for record in records if (value := accuracy_of(record)) is not None]
    with_tool = sum(1 for value in tool_calls if value > 0)
    observations = sum(1 for record in records if has_observation(record.get("output", "")))

    print(f"samples: {len(records)}  steps: {steps if len(steps) <= 10 else f'{steps[0]}..{steps[-1]} ({len(steps)})'}")
    print(
        f"tool calls/sample: {mean(tool_calls):.2f}  samples with >=1 call: "
        f"{with_tool}/{len(records)} ({with_tool / len(records):.1%})"
    )
    print(f"observation 出现在轨迹里的样本: {observations}  平均 assistant 轮数: {mean(turns):.2f}")
    if accs:
        print(f"acc: {mean(accs):.1%}  (有 acc 字段的 {len(accs)} 条)")

    ok, total = success_counts(records)
    print(
        f"工具执行成功: {rate(ok, total)}   至少一次成功的轨迹: "
        f"{rate(trajectories_with_success(records), len(records))}"
    )
    positions = positions_of(records)
    if positions:
        print(
            f"首次调用位置: 中位 {statistics.median(positions):.2f}  均值 {mean(positions):.2f}"
            "（<tool_call> 起点/总字符数，越小越早）"
        )

    if with_tool == 0:
        print("!!! 一条工具调用都没有：先查 tool_config_path / PYTHONPATH / hermes 解析器")
    elif observations < with_tool:
        print("!!! 有 <tool_call> 但没有 <tool_response>：工具执行或解析可能失败")
    elif total and ok == 0:
        print("!!! 有 observation 但一次都没跑通：看 stderr，可能是代码或沙箱的问题")


def print_layering(records: list[dict]) -> None:
    """按答对/答错分组看长度和执行成功率（ReTool §3.3 的做法，Day 32 用）。"""
    groups: dict[str, list[dict]] = {"答对": [], "答错": []}
    for record in records:
        acc = accuracy_of(record)
        if acc is None:
            continue
        groups["答对" if acc >= 1.0 else "答错"].append(record)
    if not groups["答对"] or not groups["答错"]:
        return

    print("按 acc 分层：")
    for name, group in groups.items():
        lengths = [len(record.get("output", "")) for record in group]
        ok, total = success_counts(group)
        calls = mean([count_tool_calls(record.get("output", "")) for record in group])
        print(
            f"  {name}: n={len(group)}  平均 {mean(lengths):.0f} 字符  调用 {calls:.2f} 次/条"
            f"  执行成功 {rate(ok, total)}"
        )


def print_step_table(records: list[dict]) -> None:
    """多条 step 时打趋势表：长度、调用率、执行成功率、首次调用位置、acc。"""
    steps = sorted({record.get("step") for record in records if record.get("step") is not None})
    if len(steps) < 2:
        return

    header = f"  {'step':>5} {'n':>4} {'call%':>6} {'calls':>6} {'exec%':>6} {'first':>6} {'acc%':>6} {'chars':>6}"
    print("按 step（call%=有调用的样本占比，exec%=执行成功率，first=首次调用位置）：")
    print(header)
    for step in steps:
        group = [record for record in records if record.get("step") == step]
        calls = [count_tool_calls(record.get("output", "")) for record in group]
        ok, total = success_counts(group)
        positions = positions_of(group)
        accs = [value for record in group if (value := accuracy_of(record)) is not None]
        lengths = [len(record.get("output", "")) for record in group]
        call_ratio = sum(1 for count in calls if count > 0) / len(group)
        exec_ratio = ok / total if total else float("nan")
        first = statistics.median(positions) if positions else float("nan")
        acc_ratio = mean(accs) if accs else float("nan")
        print(
            f"  {step:>5} {len(group):>4} {call_ratio:>6.1%}"
            f" {mean(calls):>6.2f} {exec_ratio:>6.1%}"
            f" {first:>6.2f} {acc_ratio:>6.1%}"
            f" {mean(lengths):>6.0f}"
        )


def print_record(record: dict, index: int, max_chars: int) -> None:
    output = record.get("output", "")
    acc = accuracy_of(record)
    acc_text = "?" if acc is None else f"{acc:g}"
    print(
        f"\n--- #{index} step={record.get('step')} score={record.get('score')} acc={acc_text} "
        f"tool_calls={count_tool_calls(output)} turns={count_assistant_turns(output)} "
        f"obs={'yes' if has_observation(output) else 'no'}"
    )
    if record.get("gts") is not None:
        print(f"gold: {record['gts']}")
    text = output if len(output) <= max_chars else output[:max_chars] + f"\n…(截断，共 {len(output)} 字符)"
    print(text)


def main() -> int:
    args = parse_args()
    records = load_records(collect_files(args.paths))
    if args.step is not None:
        records = [record for record in records if record.get("step") == args.step]
    if args.only_wrong:
        records = [record for record in records if accuracy_of(record) == 0.0]
    if not records:
        print("没有匹配的样本", file=sys.stderr)
        return 1

    print_summary(records)
    print_layering(records)
    print_step_table(records)
    for index, record in enumerate(records[: args.show], 1):
        print_record(record, index, args.max_chars)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
