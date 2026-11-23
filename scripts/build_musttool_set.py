#!/usr/bin/env python3
"""合成「必须用工具」的小评测集（E1，见 notes/day34.md §19 与 PLAN 阶段 3.6）。

**要回答的问题**：工具在「模型自己算不动」的题上到底有没有净收益？

现有所有评测集（GSM8K / MATH）都不是为这个问题设计的——它们是**推理题**，算术只是中间步骤，
所以工具的价值被「读题错误」淹没了（Day 34 的失败模式分析：78% 的错题是式子建错，不是算错）。
这个集子反过来：**推理难度压到最低（直接给算式），算术难度拉到模型必然出错**。

六个家族（id 前缀即家族名，便于事后按家族拆判读）：

| 家族 | 内容 | 期望 |
|---|---|---|
| `big_mul` | 两个四位数相乘 | 手算易错，Python 精确 |
| `big_div` | 六位数整除三位数 | 同上 |
| `long_sum` | 三十个四位数连加 | 同上 |
| `mod_pow` | a^b mod m | 手算几乎不可能 |
| `iterate` | 线性递推 12 次 | 累积误差 |
| `easy` | 两个一位/两位数相乘 | **控制组**：两组都该接近满分，用来确认「工具没有额外伤害」 |

**判分**：全部是整数答案，用 `dataset="gsm8k"` 的数值判分即可；answer 字段写成 GSM8K 的 `#### N` 形式。

生成是**确定性**的（固定 seed），所以同一份 seed 永远得到同一份题集，实验可复现。
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Item:
    id: str
    question: str
    gold: str
    family: str
    # 便于单测独立复算，不参与评测
    meta: dict = field(default_factory=dict)

    def to_row(self) -> dict:
        return {
            "id": self.id,
            "question": self.question,
            "answer": f"#### {self.gold}",
            "family": self.family,
        }


def _big_mul(rng: random.Random, idx: int) -> Item:
    a, b = rng.randint(1000, 9999), rng.randint(1000, 9999)
    return Item(
        id=f"big_mul-{idx:03d}",
        question=f"Compute {a} × {b} exactly. Put the final answer in \\boxed{{}}.",
        gold=str(a * b),
        family="big_mul",
        meta={"a": a, "b": b},
    )


def _big_div(rng: random.Random, idx: int) -> Item:
    # 除数取两位数、商取五位数：这样**答案本身**就是五位长数（手算容易抄错位），
    # 最初写成"六位数÷三位数"时答案是三位数，等于把难度放在被除数上、答案却很短。
    d, q = rng.randint(11, 97), rng.randint(10000, 99999)
    n = d * q
    return Item(
        id=f"big_div-{idx:03d}",
        question=f"Compute {n} ÷ {d} exactly. Put the final answer in \\boxed{{}}.",
        gold=str(q),
        family="big_div",
        meta={"n": n, "d": d},
    )


def _long_sum(rng: random.Random, idx: int) -> Item:
    terms = [rng.randint(1000, 9999) for _ in range(30)]
    expr = " + ".join(str(t) for t in terms)
    return Item(
        id=f"long_sum-{idx:03d}",
        question=f"Add these numbers exactly: {expr}. Put the final answer in \\boxed{{}}.",
        gold=str(sum(terms)),
        family="long_sum",
        meta={"terms": terms},
    )


def _mod_pow(rng: random.Random, idx: int) -> Item:
    a, b, m = rng.randint(10, 99), rng.randint(7, 13), rng.randint(100, 999)
    return Item(
        id=f"mod_pow-{idx:03d}",
        question=f"Compute {a}^{b} mod {m} exactly. Put the final answer in \\boxed{{}}.",
        gold=str(pow(a, b, m)),
        family="mod_pow",
        meta={"a": a, "b": b, "m": m},
    )


def _iterate(rng: random.Random, idx: int) -> Item:
    x0, a, b, n = rng.randint(1, 9), rng.randint(2, 9), rng.randint(100, 999), 12
    x = x0
    for _ in range(n):
        x = a * x + b
    return Item(
        id=f"iterate-{idx:03d}",
        question=(
            f"Let x_0 = {x0}, and for k ≥ 0 let x_(k+1) = {a}·x_k + {b}. "
            f"Compute x_{n} exactly. Put the final answer in \\boxed{{}}."
        ),
        gold=str(x),
        family="iterate",
        meta={"x0": x0, "a": a, "b": b, "n": n},
    )


def _easy(rng: random.Random, idx: int) -> Item:
    a, b = rng.randint(2, 12), rng.randint(2, 12)
    return Item(
        id=f"easy-{idx:03d}",
        question=f"Compute {a} × {b}. Put the final answer in \\boxed{{}}.",
        gold=str(a * b),
        family="easy",
        meta={"a": a, "b": b},
    )


# 每个家族的生成器与默认题量
GENERATORS = {
    "big_mul": _big_mul,
    "big_div": _big_div,
    "long_sum": _long_sum,
    "mod_pow": _mod_pow,
    "iterate": _iterate,
    "easy": _easy,
}
DEFAULT_COUNTS = {"big_mul": 30, "big_div": 30, "long_sum": 30, "mod_pow": 30, "iterate": 30, "easy": 50}
HARD_FAMILIES = ("big_mul", "big_div", "long_sum", "mod_pow", "iterate")


def build(counts: dict[str, int] | None = None, seed: int = 0) -> list[Item]:
    """按固定顺序生成题集；同一 seed 结果完全一致。"""
    counts = {**DEFAULT_COUNTS, **(counts or {})}
    items: list[Item] = []
    for family, n in counts.items():
        rng = random.Random(f"{seed}:{family}")  # 每个家族独立随机流，改一个不影响其它
        for i in range(1, n + 1):
            items.append(GENERATORS[family](rng, i))
    return items


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/datasets/musttool.jsonl")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    items = build(seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item.to_row(), ensure_ascii=False) + "\n")

    per = {fam: sum(1 for it in items if it.family == fam) for fam in DEFAULT_COUNTS}
    print(f"写入 {out}：{len(items)} 题  {per}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
