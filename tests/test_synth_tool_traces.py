"""冷启动 SFT 合成脚本的测试：算术识别、格式一致性、答案复核。

格式一致性是重点——assistant 的 ``content`` 不能含 ``<tool_call>`` 文本、工具回包必须是
``role: "tool"``，这两条对应 verl ``ToolAgentLoop`` 的真实行为，写错了 SFT 与 RL 的
token 分布就对不上，而且**跑起来不会报错**，只会让效果莫名其妙地差。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "synth_tool_traces.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("synth_tool_traces", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    # dataclass 需要模块已注册进 sys.modules，否则解析注解时拿到 None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


synth = _load_module()


def fake_execute(value: str):
    """不真起子进程：按 code 里的算式返回固定 stdout。"""
    from agentic_rl.sandbox.python_exec import ExecResult

    def _run(code: str) -> ExecResult:
        assert "print(" in code, code
        return ExecResult(stdout=value, stderr="", exit_code=0, timed_out=False, duration_s=0.01)

    return _run


# ---------------------------------------------------------------- 算术识别

def test_worthy_skips_trivial_and_keeps_expensive():
    assert not synth.is_worthy("2 + 2")
    assert not synth.is_worthy("12 * 3")  # 两位数乘法，心算即可
    assert synth.is_worthy("80000 + 50000")  # 五位数操作数
    assert synth.is_worthy("7 / 2")  # 除法必外包
    assert synth.is_worthy("2 * 3 + 4 * 5")  # 两个以上运算符


def test_find_candidates_skips_boxed_and_respects_cap():
    text = "First 80000 + 50000 = 130000, then 130000 * 0.15 = 19500, so \\boxed{149500}."
    cands = synth.find_candidates(text, max_candidates=1)
    assert len(cands) == 1
    assert cands[0].expr == "80000 + 50000"
    assert "130000" in text[cands[0].start : cands[0].end]  # 等于号后面的结果一起被吃掉

    boxed_only = synth.find_candidates("The answer is \\boxed{80000 + 50000}.")
    assert boxed_only == []


def test_normalize_expr_handles_unicode_ops_and_commas():
    assert synth.normalize_expr("1,000 × 2") == "1000 * 2"
    assert synth.normalize_expr("80,000 ÷ 4") == "80000 / 4"


def test_find_candidates_no_overlap_when_capped():
    text = "a 80000 + 50000 then 90000 * 3 then 1234 * 5678 end"
    cands = synth.find_candidates(text, max_candidates=2)
    spans = [(c.start, c.end) for c in cands]
    for (_, e1), (s2, _) in zip(spans, spans[1:]):
        assert e1 <= s2, f"片段重叠: {spans}"


# ---------------------------------------------------------------- 记录格式

def test_build_record_matches_verl_multiturn_format():
    cot = "Let me compute 80000 + 50000 = 130000, then 130000 * 0.15 = 19500. So \\boxed{19500}."
    record = synth.build_record(
        problem_id="p1",
        question="Q?",
        cot=cot,
        gold="19500",
        execute=fake_execute("130000"),
        max_calls=1,
    )
    messages = record["messages"]
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"

    assistant_turns = [m for m in messages if m["role"] == "assistant"]
    assert assistant_turns[0]["tool_calls"], "第一条 assistant 必须带 tool_calls"
    # content 里不能残留 <tool_call> 文本，否则和 hermes 解析后的真实分布不一致
    for turn in assistant_turns:
        assert "<tool_call>" not in str(turn["content"])

    call = assistant_turns[0]["tool_calls"][0]
    assert call["type"] == "function"
    assert call["function"]["name"] == "python"
    args = json.loads(call["function"]["arguments"])
    assert "print(" in args["code"]

    tool_messages = [m for m in messages if m["role"] == "tool"]
    assert len(tool_messages) == 1, "工具回包必须是 role: tool（不是 user）"
    assert str(tool_messages[0]["content"]).startswith("<observation>")
    assert record["num_tool_calls"] == 1
    assert record["source"] == "synth_tool"


def test_build_record_direct_mode_has_no_tool_calls():
    cot = "Compute 80000 + 50000 in my head. So \\boxed{130000}."
    record = synth.build_record(
        problem_id="p2",
        question="Q?",
        cot=cot,
        gold="130000",
        execute=fake_execute("130000"),
        mode="direct",
    )
    messages = record["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant"]
    assert "tool_calls" not in messages[-1]
    assert record["num_tool_calls"] == 0
    assert record["source"] == "direct_cot"


def test_build_record_falls_back_to_direct_when_nothing_worth_outsourcing():
    record = synth.build_record(
        problem_id="p3",
        question="Q?",
        cot="2 + 2 = 4, so \\boxed{4}.",
        gold="4",
        execute=fake_execute("4"),
    )
    assert record["source"] == "direct_cot"
    assert record["num_tool_calls"] == 0


def test_final_answer_tail_is_preserved():
    cot = "Pre 80000 + 50000 = 130000 done. Final answer is \\boxed{130000}."
    record = synth.build_record(
        problem_id="p4", question="Q?", cot=cot, gold="130000", execute=fake_execute("130000")
    )
    assert "\\boxed{130000}" in synth.final_answer_text(record)


# ---------------------------------------------------------------- 复核与统计

def test_verify_record_rejects_broken_answer():
    record = synth.build_record(
        problem_id="p5",
        question="Q?",
        cot="So 80000 + 50000 = 130000 and \\boxed{130000}.",
        gold="42",  # 与最终答案不符
        execute=fake_execute("130000"),
    )
    assert not synth.verify_record(record)


def test_synthesize_counts_drops_and_is_deterministic():
    rows = [
        {"id": 1, "question": "Q1", "gold": "130000", "response": "80000 + 50000 = 130000 so \\boxed{130000}"},
        {"id": 2, "question": "Q2", "gold": "7", "response": "nothing numeric here"},
    ]
    a, stats_a = synth.synthesize(rows, execute=fake_execute("130000"), direct_ratio=0.0)
    b, stats_b = synth.synthesize(rows, execute=fake_execute("130000"), direct_ratio=0.0)
    assert [json.dumps(r, sort_keys=True) for r in a] == [json.dumps(r, sort_keys=True) for r in b]
    assert stats_a == stats_b
    assert stats_a["rows"] == 2
    assert stats_a["dropped_wrong_answer"] == 1  # 第 2 条答案 7 与 \boxed{...} 不符
    assert stats_a["synth_tool"] == 1


def test_synthesize_direct_ratio_produces_negatives():
    rows = [
        {"id": i, "question": f"Q{i}", "gold": "130000", "response": "80000 + 50000 = 130000 so \\boxed{130000}"}
        for i in range(4)
    ]
    records, stats = synth.synthesize(rows, execute=fake_execute("130000"), direct_ratio=0.5)
    assert stats["direct_cot"] >= 1
    assert stats["synth_tool"] >= 1
    assert len(records) == 4


@pytest.mark.parametrize("value", ["130000"])
def test_generated_code_actually_runs(value: str):
    """真跑一次沙箱，确认生成的 code 是合法 Python 且打印的确实是那个值。"""
    record = synth.build_record(
        problem_id="p6",
        question="Q?",
        cot="So 80000 + 50000 = 130000, \\boxed{130000}.",
        gold="130000",
        max_calls=1,
    )
    messages = record["messages"]
    tool_message = next(m for m in messages if m["role"] == "tool")
    assert value in str(tool_message["content"])
    assert "exit_code=0" in str(tool_message["content"])


def test_teacher_trace_helpers():
    """teacher 版合成脚本的纯函数：mix 解析、消息组装、格式校验（不联网）。"""
    import importlib.util

    path = REPO_ROOT / "scripts" / "synth_teacher_traces.py"
    spec = importlib.util.spec_from_file_location("synth_teacher", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod.parse_mix("verify:0.7,no-call:0.3") == {"verify": 0.7, "no-call": 0.3}
    assert mod.parse_mix("verify") == {"verify": 1.0}

    verify = mod.build_messages("verify", "Q")
    assert "at least" in verify[0]["content"] and verify[1]["content"] == "Q"
    no_call = mod.build_messages("no-call", "Q")
    assert "must NOT call" in no_call[0]["content"]
    natural = mod.build_messages("natural", "Q")
    assert "must NOT call" not in natural[0]["content"] and "at least" not in natural[0]["content"]

    good = {
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
                                                                 "function": {"name": "python",
                                                                              "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "<observation/>"},
            {"role": "assistant", "content": "答案是 \\boxed{3}"},
        ]
    }
    assert mod.validate_trace(good) is None

    leaked = json.loads(json.dumps(good))
    leaked["messages"][2]["content"] = '<tool_call>{"name":"python"}</tool_call>'
    assert "混进了 <tool_call>" in mod.validate_trace(leaked)

    orphan = json.loads(json.dumps(good))
    orphan["messages"][3]["tool_call_id"] = "other"
    assert "没有对应的 tool 回包" in mod.validate_trace(orphan)

    no_box = json.loads(json.dumps(good))
    no_box["messages"][-1]["content"] = "答案是 3"
    assert "\\boxed" in mod.validate_trace(no_box)
