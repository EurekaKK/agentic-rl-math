"""rollout dump 查看脚本的单元测试（Day 31）。

脚本在 ``scripts/`` 下（不在包里），用 importlib 按路径加载。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "inspect_tool_rollout.py"


def load_script():
    spec = importlib.util.spec_from_file_location("inspect_tool_rollout", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


QWEN_OUTPUT = (
    "Let me compute.\n"
    '<tool_call>\n{"name": "python", "arguments": {"code": "print(6*7)"}}\n</tool_call>\n'
    "<|im_end|><|im_start|>tool\n<tool_response>\n42\n</tool_response>\n<|im_end|>"
    "<|im_start|>assistant\nThe answer is 42.\n\\boxed{42}<|im_end|>"
)

LEGACY_OUTPUT = "assistant\nthink\n<tool_call>{\"code\": \"1\"}</tool_call>\n\ntool\n1\n\nassistant\n#### 1"


def test_count_tool_calls_and_turns_qwen_style():
    module = load_script()
    assert module.count_tool_calls(QWEN_OUTPUT) == 1
    assert module.count_assistant_turns(QWEN_OUTPUT) == 2
    assert module.has_observation(QWEN_OUTPUT) is True


def test_count_turns_legacy_style():
    module = load_script()
    assert module.count_tool_calls(LEGACY_OUTPUT) == 1
    assert module.count_assistant_turns(LEGACY_OUTPUT) == 2
    assert module.has_observation(LEGACY_OUTPUT) is True


def test_no_tool_call_is_detected():
    module = load_script()
    assert module.count_tool_calls("plain answer") == 0
    assert module.has_observation("plain answer") is False
    assert module.count_assistant_turns("plain answer") == 1


def test_has_observation_accepts_our_own_observation_tag():
    module = load_script()
    # PythonTool 直接返回 format_observation 的文本，没有 <tool_response> 也算有 observation
    assert module.has_observation(OBS_OK) is True
    assert module.has_observation("<tool_response>\n42\n</tool_response>") is True


def test_accuracy_prefers_acc_field():
    module = load_script()
    assert module.accuracy_of({"acc": 0, "score": 1.1}) == 0.0
    assert module.accuracy_of({"score": 1.1}) == 1.0
    assert module.accuracy_of({"score": 0.1}) == 0.0
    assert module.accuracy_of({}) is None


def _write_dump(tmp_path: Path) -> Path:
    dump = tmp_path / "dumps"
    dump.mkdir()
    records = [
        {"input": "q1", "output": QWEN_OUTPUT, "gts": "42", "score": 1.1, "acc": 1, "step": 1},
        {"input": "q2", "output": "no tool, wrong", "gts": "7", "score": 0.0, "acc": 0, "step": 1},
        {"input": "q3", "output": LEGACY_OUTPUT, "gts": "1", "score": 1.0, "step": 2},
    ]
    (dump / "1.jsonl").write_text("\n".join(json.dumps(r) for r in records[:2]), encoding="utf-8")
    (dump / "2.jsonl").write_text(json.dumps(records[2]), encoding="utf-8")
    return dump


def test_main_prints_summary_and_samples(tmp_path, monkeypatch, capsys):
    module = load_script()
    dump = _write_dump(tmp_path)
    monkeypatch.setattr(sys, "argv", ["inspect_tool_rollout.py", str(dump), "--show", "1"])

    assert module.main() == 0
    out = capsys.readouterr().out
    assert "samples: 3" in out
    assert "tool calls/sample: 0.67" in out
    assert "samples with >=1 call: 2/3 (66.7%)" in out
    assert "acc: 66.7%" in out
    assert "#1 step=1" in out and "turns=2" in out


def test_main_filters_by_step_and_wrong(tmp_path, monkeypatch, capsys):
    module = load_script()
    dump = _write_dump(tmp_path)
    monkeypatch.setattr(sys, "argv", ["inspect_tool_rollout.py", str(dump), "--step", "1", "--only-wrong"])

    assert module.main() == 0
    out = capsys.readouterr().out
    assert "samples: 1" in out
    assert "!!! 一条工具调用都没有" in out


OBS_OK = (
    "<observation>\npython exit_code=0 duration=0.01s\nstdout:\n42\nstderr:\n(empty)\n</observation>"
)
OBS_FAIL = (
    "<observation>\npython exit_code=1 duration=0.02s\n"
    "stdout:\n(empty)\nstderr:\nZeroDivisionError\n</observation>"
)
OBS_TIMEOUT = (
    "<observation>\npython timed_out=True duration=5.00s\n"
    "stdout:\n(empty)\nstderr:\n(empty)\n</observation>"
)


def test_tool_outcomes_detects_success_failure_and_timeout():
    module = load_script()
    text = OBS_OK + OBS_FAIL + OBS_TIMEOUT
    assert module.tool_outcomes(text) == [True, False, False]
    assert module.tool_outcomes("no tool at all") == []
    assert module.success_counts([{"output": text}]) == (1, 3)
    assert module.trajectories_with_success([{"output": text}, {"output": "no tool"}]) == 1


def test_tool_outcomes_ignores_header_printed_inside_tool_call():
    module = load_script()
    fake = (
        '<tool_call>\n{"name": "python", "arguments": {"code": "print(\'python exit_code=0\')"}}\n'
        "</tool_call>"
    )
    assert module.tool_outcomes(fake) == []
    # 真的没执行过：有 tool_call 但 observation 为 0，成功率不会被自己打印的字串骗到
    assert module.success_counts([{"output": fake}]) == (0, 0)


def test_first_call_position():
    module = load_script()
    assert module.first_call_position("plain answer") is None
    assert module.first_call_position("") is None
    assert module.first_call_position("ab<tool_call>") == 2 / 13
    # 纯尾部调用：位置接近 1
    assert module.first_call_position("x" * 200 + "<tool_call>") > 0.9


def _write_obs_dump(tmp_path: Path) -> Path:
    """两个 step、四个样本，覆盖成功/失败/超时/无调用，用来验分层和趋势表。"""
    dump = tmp_path / "obs_dumps"
    dump.mkdir()
    step1 = [
        {"output": "think<tool_call>{\"code\": \"print(6*7)\"}</tool_call>" + OBS_OK + "\\boxed{42}", "acc": 1, "step": 1},
        {"output": "<tool_call>a</tool_call>" + OBS_OK + "<tool_call>b</tool_call>" + OBS_FAIL, "acc": 0, "step": 1},
    ]
    step2 = [
        {"output": "<tool_call>c</tool_call>" + OBS_TIMEOUT, "acc": 0, "step": 2},
        {"output": "no tool, straight answer", "acc": 1, "step": 2},
    ]
    (dump / "1.jsonl").write_text("\n".join(json.dumps(r) for r in step1), encoding="utf-8")
    (dump / "2.jsonl").write_text("\n".join(json.dumps(r) for r in step2), encoding="utf-8")
    return dump


def test_summary_reports_success_rate_and_first_position(tmp_path, monkeypatch, capsys):
    module = load_script()
    dump = _write_obs_dump(tmp_path)
    monkeypatch.setattr(sys, "argv", ["inspect_tool_rollout.py", str(dump)])

    assert module.main() == 0
    out = capsys.readouterr().out
    assert "工具执行成功: 2/4 (50.0%)" in out
    assert "至少一次成功的轨迹: 2/4 (50.0%)" in out
    # 首次调用位置：step1 首条 5/…，只检查指标行存在且给了中位数
    assert "首次调用位置: 中位 0." in out


def test_layering_splits_by_accuracy(tmp_path, monkeypatch, capsys):
    module = load_script()
    dump = _write_obs_dump(tmp_path)
    monkeypatch.setattr(sys, "argv", ["inspect_tool_rollout.py", str(dump)])

    assert module.main() == 0
    out = capsys.readouterr().out
    assert "按 acc 分层：" in out
    # 答对组：1 次成功执行（另一条没调工具）；答错组：3 次执行里成功 1 次
    assert "答对: n=2" in out and "执行成功 1/1 (100.0%)" in out
    assert "答错: n=2" in out and "执行成功 1/3 (33.3%)" in out


def test_step_table_only_with_multiple_steps(tmp_path, monkeypatch, capsys):
    module = load_script()
    dump = _write_obs_dump(tmp_path)
    monkeypatch.setattr(sys, "argv", ["inspect_tool_rollout.py", str(dump)])

    assert module.main() == 0
    out = capsys.readouterr().out
    assert "按 step（call%=有调用的样本占比" in out
    assert "call%" in out and "exec%" in out and "first" in out
    # 单 step 时不打表
    monkeypatch.setattr(sys, "argv", ["inspect_tool_rollout.py", str(dump), "--step", "1"])
    assert module.main() == 0
    out = capsys.readouterr().out
    assert "按 step（" not in out
