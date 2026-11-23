"""E1「必须用工具」题集的测试：确定性、答案独立复算、难度前提成立。

这里的测试不是走过场——题集如果自己算错，整个 E1 实验的结论就废了。
所以每条 gold 都用**另一条路径**重算（不复用生成器里的表达式），并且检查
「难题的答案确实大到模型手算会出错」这个前提。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "build_musttool_set.py"


def _load():
    spec = importlib.util.spec_from_file_location("build_musttool_set", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


build_set = _load()


def test_generation_is_deterministic():
    a = [it.to_row() for it in build_set.build(seed=7)]
    b = [it.to_row() for it in build_set.build(seed=7)]
    assert a == b
    c = [it.to_row() for it in build_set.build(seed=8)]
    assert a != c, "换 seed 应该换题"


def test_all_gold_values_recompute_independently():
    for item in build_set.build():
        m = item.meta
        if item.family == "big_mul" or item.family == "easy":
            expected = m["a"] * m["b"]
        elif item.family == "big_div":
            expected = m["n"] // m["d"]
            assert m["n"] % m["d"] == 0, "除法家族必须整除"
        elif item.family == "long_sum":
            expected = sum(m["terms"])
        elif item.family == "mod_pow":
            expected = m["a"] ** m["b"] % m["m"]
        elif item.family == "iterate":
            x = m["x0"]
            for _ in range(m["n"]):
                x = m["a"] * x + m["b"]
            expected = x
        else:  # pragma: no cover
            raise AssertionError(item.family)
        assert int(item.gold) == expected, f"{item.id} gold 算错：{item.gold} != {expected}"


def test_hard_families_are_actually_hard():
    """难题的答案要足够大：手算两位以上就极易出错，这是这个集的立论前提。"""
    for item in build_set.build():
        if item.family == "mod_pow":
            # 模运算的答案天然受 m 限制（≤3 位），难度在「要先把 a^b 算出来」
            assert 0 <= int(item.gold) < item.meta["m"]
            continue
        if item.family in build_set.HARD_FAMILIES:
            digits = len(item.gold.lstrip("-"))
            assert digits >= 5, f"{item.id} 答案只有 {digits} 位，不够难（{item.gold}）"


def test_easy_control_stays_easy():
    """控制组必须保持简单，否则无法区分「工具的收益」和「题变难了」。"""
    for item in build_set.build():
        if item.family == "easy":
            assert 4 <= int(item.gold) <= 144


def test_rows_match_eval_schema(tmp_path: Path):
    """写出来的 jsonl 必须能被 eval 的 load_problems 直接读（gsm8k 数值判分）。"""
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from agentic_rl.eval.datasets import load_problems

    out = tmp_path / "musttool.jsonl"
    items = build_set.build()
    with out.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item.to_row(), ensure_ascii=False) + "\n")

    problems = load_problems(out, "gsm8k")
    assert len(problems) == len(items)
    assert problems[0].gold == str(int(items[0].gold))
    assert "\\boxed" in problems[0].question


def test_ids_are_unique_and_family_prefixed():
    items = build_set.build()
    ids = [it.id for it in items]
    assert len(ids) == len(set(ids))
    for it in items:
        assert it.id.startswith(it.family + "-"), "id 前缀必须是家族名，判读时要按它拆分"
