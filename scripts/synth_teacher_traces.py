#!/usr/bin/env python3
"""用强模型（deepseek-v4.1-flash, reasoning_effort=high）真实跑工具，合成冷启动 SFT 轨迹。

和 `synth_tool_traces.py` 互补，两个都保留：

| | synth_tool_traces（规则版） | 本脚本（teacher 版） |
|---|---|---|
| 推理文字 | 我们自己 ckpt 的正确 CoT | **强模型现场生成** |
| 工具调用 | 正则找算术片段后**规则插入** | **模型自己决定**（function calling） |
| 多轮行为 | 无（一次调用） | **有**：真执行、真 observation |
| 成本 | 0 | 实测约 1.1–2.5k tokens/题 |

**为什么必须用外部强模型当老师**：我们自己的 ckpt 全在两个极端（E8/sel140mix 调用率 1.00，
base+cot_first 0.01），拿它们当老师会把坏习惯一起蒸馏进来。

**为什么需要 `--policy verify`**：2026-11-29 实测，GSM8K/MATH 这两类题在「自然决策」下
老师**一次都不调工具**（0/18）——题本身心算就够。要靠这类题产生「该调就调」的示范，
必须显式要求「关键计算至少用工具跑一次」；`no-call` 模式则反过来禁止调用，提供负样本。

格式必须与 verl 的 `ToolAgentLoop` 一致（见 `synth_tool_traces.py` 的说明）：
assistant 的 `content` 只放调用前的推理文字，调用放 `tool_calls` 字段，
工具回包是 `{"role": "tool", "tool_call_id": ..., "content": ...}`。

    python scripts/synth_teacher_traces.py --limit 20 --out /tmp/pilot.jsonl
    python scripts/synth_teacher_traces.py --limit 3000 --workers 8 \\
        --mix "verify:0.7,no-call:0.3" --out data/processed/sft_teacher_gsm8k.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl.agent.parse import format_observation  # noqa: E402
from agentic_rl.rewards.answer import grade  # noqa: E402
from agentic_rl.sandbox.python_exec import run_python  # noqa: E402
from agentic_rl.tools.python_tool import PYTHON_TOOL_SCHEMA  # noqa: E402

API = "https://api.deepseek.com/chat/completions"
SYSTEM = """You are a math problem solver with access to a Python interpreter tool.

Use the tool for arithmetic that is long or easy to get wrong (many digits, chained
multiplications, big powers, long sums, brute force). Do NOT use it for one or two small
operations you can do exactly in your head — call it only when it actually saves you.

Each call runs in a fresh process: variables from earlier calls are NOT kept.
When you know the final answer, stop calling the tool and write it in \\boxed{}."""

VERIFY_HINT = """

For THIS problem: the decisive computation is worth outsourcing. Consult the tool at least
once to carry out or verify the key arithmetic before you write the final answer. Do not
call it for trivial one-digit steps, and do not re-plan after an observation."""

NO_CALL_HINT = """

For THIS problem: it is simple enough that you must NOT call the tool. Solve it by reasoning
alone and write the final answer in \\boxed{}."""


def api_key() -> str:
    path = Path.home() / ".pi" / "agent" / "auth.json"
    key = json.loads(path.read_text()).get("deepseek", {}).get("key")
    if not key:
        raise SystemExit("~/.pi/agent/auth.json 里没有 deepseek 的 key")
    return key


def chat(key: str, body: dict, retries: int = 3) -> dict:
    last: object = None
    for attempt in range(1, retries + 1):
        request = urllib.request.Request(
            API,
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            last = f"HTTP {exc.code}: {exc.read().decode()[:200]}"
        except Exception as exc:  # noqa: BLE001 - 网络抖动都重试
            last = str(exc)
        time.sleep(2 * attempt)
    raise RuntimeError(f"API 连续 {retries} 次失败：{last}")


def build_messages(policy: str, question: str) -> list[dict]:
    """按 policy 组装初始消息。policy 决定老师被允许/鼓励怎么用工具。"""
    system = SYSTEM
    if policy == "verify":
        system += VERIFY_HINT
    elif policy == "no-call":
        system += NO_CALL_HINT
    return [{"role": "system", "content": system}, {"role": "user", "content": question}]


def run_trace(
    key: str,
    question: str,
    *,
    model: str,
    effort: str,
    max_turns: int,
    policy: str = "verify",
) -> tuple[list[dict], str, int, dict]:
    """让老师真跑一次，返回 (messages, final_text, n_calls, usage)。"""
    allow_calls = policy != "no-call"
    messages = build_messages(policy, question)
    calls = 0
    usage = {"prompt": 0, "completion": 0}
    final = ""
    for _ in range(max_turns + 1):
        body = {
            "model": model,
            "messages": messages,
            "reasoning_effort": effort,
            "max_tokens": 8000,
        }
        if allow_calls:
            body["tools"] = [PYTHON_TOOL_SCHEMA]
        reply = chat(key, body)
        used = reply.get("usage") or {}
        usage["prompt"] += used.get("prompt_tokens", 0)
        usage["completion"] += used.get("completion_tokens", 0)
        message = reply["choices"][0]["message"]
        tool_calls = message.get("tool_calls") or []
        assistant = {"role": "assistant", "content": message.get("content") or ""}
        if tool_calls:
            assistant["tool_calls"] = [
                {"id": tc["id"], "type": "function", "function": dict(tc["function"])}
                for tc in tool_calls
            ]
        messages.append(assistant)
        if not tool_calls:
            final = message.get("content") or ""
            break
        for tc in tool_calls:
            calls += 1
            try:
                code = json.loads(tc["function"]["arguments"]).get("code", "")
            except json.JSONDecodeError:
                code = ""
            observation = (
                "error: missing `code` argument"
                if not code
                # 用和训练/评测同一个格式化函数，四组对比才可比
                else format_observation(run_python(code))
            )
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": observation})
    return messages, final, calls, usage


def parse_mix(spec: str) -> dict[str, float]:
    """``"verify:0.7,no-call:0.3"`` → dict。"""
    weights: dict[str, float] = {}
    for part in spec.split(","):
        name, _, value = part.partition(":")
        if name.strip():
            weights[name.strip()] = float(value or 1.0)
    if not weights:
        raise SystemExit(f"--mix 解析不出权重：{spec!r}")
    return weights


def validate_trace(record: dict) -> str | None:
    """SFT 数据必须满足的格式不变量；返回错误描述或 None。

    这些是 verl `ToolAgentLoop` 能正确解析的前提，写错不会报错、只会让效果莫名变差
    （见 `synth_tool_traces.py` 的说明）。
    """
    messages = record["messages"]
    if not messages or messages[0]["role"] != "system":
        return "首条不是 system"
    for index, message in enumerate(messages):
        if message["role"] == "assistant" and "<tool_call>" in (message.get("content") or ""):
            return f"第 {index} 条 assistant 的 content 里混进了 <tool_call> 文本"
        for call in message.get("tool_calls") or []:
            window = messages[index + 1 : index + 2 + len(message["tool_calls"])]
            if not any(m["role"] == "tool" and m.get("tool_call_id") == call["id"] for m in window):
                return f"第 {index} 条的 tool_call {call['id']} 没有对应的 tool 回包"
    last = messages[-1]
    if last["role"] != "assistant" or "\\boxed" not in (last.get("content") or ""):
        return "最后一条不是带 \\boxed 的 assistant"
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed/gsm8k_train.parquet")
    parser.add_argument("--dataset", default="gsm8k", choices=["gsm8k", "math"])
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--effort", default="high")
    parser.add_argument("--max-turns", type=int, default=3)
    parser.add_argument("--mix", default="verify:1.0", help="如 verify:0.7,no-call:0.3")
    parser.add_argument("--policy", default=None, help="覆盖 --mix 里所有模式的行为")
    parser.add_argument("--workers", type=int, default=1, help="并发线程；8 线程可把 5000 题压到 ~40 min")
    parser.add_argument("--out", required=True)
    parser.add_argument("--stats", default=None)
    args = parser.parse_args()

    from agentic_rl.eval.datasets import load_problems

    problems = load_problems(Path(args.data), args.dataset)
    random.Random(args.seed).shuffle(problems)
    problems = problems[args.offset : args.offset + args.limit]

    weights = parse_mix(args.mix)
    modes = list(weights)
    mode_weights = list(weights.values())
    key = api_key()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stats: dict = {
        "model": args.model,
        "effort": args.effort,
        "requested": len(problems),
        "kept": 0,
        "rejected_wrong": 0,
        "rejected_no_final": 0,
        "rejected_format": 0,
        "call_hist": {},
        "tokens": {"prompt": 0, "completion": 0},
        "by_mode": {},
    }
    lock = threading.Lock()
    started = time.time()
    out_file = out_path.open("w")

    def one(item: tuple[int, object]) -> None:
        index, problem = item
        mode = random.choices(modes, weights=mode_weights)[0]
        policy = args.policy or mode
        try:
            messages, final, calls, usage = run_trace(
                key,
                problem.question,
                model=args.model,
                effort=args.effort,
                max_turns=args.max_turns,
                policy=policy,
            )
        except Exception as exc:  # noqa: BLE001 - 单题失败不该中断整批
            print(f"[{index}/{len(problems)}] API 失败：{exc}", file=sys.stderr, flush=True)
            return

        result = grade(final, problem.gold, problem.dataset) if final else None
        record = {
            "id": problem.id,
            "dataset": problem.dataset,
            "question": problem.question,
            "gold": problem.gold,
            "mode": mode,
            "n_calls": calls,
            "messages": messages,
        }
        problem_error = validate_trace(record) if (result and result.correct) else None
        if result is None:
            status = "no-final"
        elif not result.correct:
            status = "wrong"
        elif problem_error:
            status = "bad-format"
        else:
            status = "kept"

        with lock:
            stats["tokens"]["prompt"] += usage["prompt"]
            stats["tokens"]["completion"] += usage["completion"]
            if status == "no-final":
                stats["rejected_no_final"] += 1
            elif status == "wrong":
                stats["rejected_wrong"] += 1
            elif status == "bad-format":
                stats["rejected_format"] += 1
            else:
                stats["kept"] += 1
                stats["call_hist"][str(calls)] = stats["call_hist"].get(str(calls), 0) + 1
                stats["by_mode"][mode] = stats["by_mode"].get(mode, 0) + 1
                out_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_file.flush()
            print(
                f"[{index}/{len(problems)}] {mode:8s} calls={calls} {status:9s} "
                f"tok={usage['prompt']}+{usage['completion']}"
                + (f" | {problem_error}" if problem_error else ""),
                flush=True,
            )

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        list(pool.map(one, enumerate(problems, start=1)))
    out_file.close()

    stats["elapsed_s"] = round(time.time() - started, 1)
    stats_path = Path(args.stats or str(out_path).replace(".jsonl", ".stats.json"))
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
