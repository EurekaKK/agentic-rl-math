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

注意：这里数出来的 ``tool_calls`` 是**文本里**的 ``<tool_call>`` 个数，和训练日志里
``tool_calls`` 指标口径可能差一点（解析失败的那次调用也会被数到），够冒烟用。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

TOOL_CALL_RE = re.compile(r"<tool_call>")
TOOL_RESPONSE_RE = re.compile(r"<tool_response>")
ASSISTANT_HEADER_RE = re.compile(r"<\|im_start\|>assistant")
LEGACY_ASSISTANT_RE = re.compile(r"^assistant$", re.MULTILINE)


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
    return bool(TOOL_RESPONSE_RE.search(output)) or "\ntool\n" in output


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
    if with_tool == 0:
        print("!!! 一条工具调用都没有：先查 tool_config_path / PYTHONPATH / hermes 解析器")
    elif observations < with_tool:
        print("!!! 有 <tool_call> 但没有 <tool_response>：工具执行或解析可能失败")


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
    for index, record in enumerate(records[: args.show], 1):
        print_record(record, index, args.max_chars)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
