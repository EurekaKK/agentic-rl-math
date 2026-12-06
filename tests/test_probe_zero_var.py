"""GRPO 零方差组探针与 E-cost 脚本默认配置回归测试。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_probe_module():
    spec = importlib.util.spec_from_file_location("probe_zero_var", REPO_ROOT / "scripts/probe_zero_var.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_select_probe_items_balances_easy_and_hard():
    mod = _load_probe_module()
    items = (
        [{"id": f"e{i}", "family": "easy", "question": f"{i} * 2"} for i in range(30)]
        + [{"id": f"m{i}", "family": "big_mul", "question": "1234 * 5678"} for i in range(10)]
        + [{"id": f"d{i}", "family": "big_div", "question": "9999 / 3"} for i in range(10)]
    )
    selected = mod.select_probe_items(items, easy_limit=15, hard_per_family=3)
    assert len(selected) == 15 + 3 + 3
    assert sum(1 for x in selected if x["family"] == "easy") == 15
    assert sum(1 for x in selected if x["family"] == "big_mul") == 3
    assert sum(1 for x in selected if x["family"] == "big_div") == 3


def test_summarize_call_groups_detects_deadlock_and_mixed():
    mod = _load_probe_module()
    call = '<tool_call>\n{"name": "python", "arguments": {"code": "print(1)"}}\n</tool_call>'
    nocall = "The answer is \\boxed{99}."

    families = ["easy", "easy", "big_mul", "big_mul"]
    grouped = [
        [call, call, call, call],          # easy #1: 4/4 全调死锁
        [call, nocall, nocall, nocall],    # easy #2: 1/4 混合组（有梯度）
        [call, call, call, call],          # big_mul #1: 4/4 全调
        [nocall, nocall, nocall, nocall],  # big_mul #2: 0/4 全不调
    ]
    stats = {s.family: s for s in mod.summarize_call_groups(families, grouped)}

    assert stats["easy"].n_problems == 2
    assert stats["easy"].call_rate == pytest.approx(5 / 8)
    assert stats["easy"].all_call_ratio == pytest.approx(0.5)
    assert stats["easy"].all_nocall_ratio == pytest.approx(0.0)
    assert stats["easy"].mixed_ratio == pytest.approx(0.5)

    assert stats["big_mul"].all_call_ratio == pytest.approx(0.5)
    assert stats["big_mul"].all_nocall_ratio == pytest.approx(0.5)
    assert stats["big_mul"].mixed_ratio == pytest.approx(0.0)


def test_format_report_flags_deadlock():
    mod = _load_probe_module()
    call = '<tool_call>\n{"name": "python", "arguments": {"code": "print(1)"}}\n</tool_call>'
    stats = mod.summarize_call_groups(["easy", "easy"], [[call, call], [call, call]])
    report = mod.format_report("test", stats)
    assert "零方差死锁" in report or "全调死锁" in report


def test_parse_temp_grid():
    mod = _load_probe_module()
    assert mod.parse_temp_grid("0.7:0.8, 1.0:1.0, 1.2") == [(0.7, 0.8), (1.0, 1.0), (1.2, 1.0)]
    with pytest.raises(ValueError):
        mod.parse_temp_grid(" , ")


def test_ecost_scripts_disable_selective_bonus_by_default():
    """防止 E-cost 再次把按家族惩罚 W=1.0 和按次成本 δ 混在一起。"""
    for rel in ("scripts/cloud/auto_ecost.sh", "scripts/cloud/run_ecost.sh"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "W=${W:-0.0}" in text, f"{rel} 必须默认关闭按家族选择性奖励（W=0.0）"
        assert "SELECTIVE_REWARD_WEIGHT=1.0" not in text, f"{rel} 不得硬编码 SELECTIVE_REWARD_WEIGHT=1.0"
