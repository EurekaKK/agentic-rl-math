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
