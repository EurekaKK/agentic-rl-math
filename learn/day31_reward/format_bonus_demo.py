"""0.1 的格式分在 GRPO 里到底起什么作用（Day 31 附加）。

我们的 reward：``score = 1.0 × 答对 + 0.1 × 格式对``（多个答案算歧义，直接 0）。
组内 advantage 是 ``(r - mean) / std``，所以：

- **全组都有格式分** → 平移，advantage 不变，格式分等于没加；
- **只有一部分有格式分** → 答错但格式对的样本，advantage 被抬高，
  模型学会「不管对不对，先写个 \\boxed{}」；
- 格式分的方差还会进入 std，把「答对/答错」的 advantage 一起缩小。

跑这个脚本，手算核对其中的一组，再看最后三条 reward hacking 路径。
"""

from __future__ import annotations

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "day21_grpo"))

from grpo_math import group_advantage  # noqa: E402

CORRECT = 1.1   # 答对 + 格式对
WRONG_FMT = 0.1  # 答错 + 格式对
WRONG = 0.0      # 答错 + 没格式

GROUPS = {
    "A 全组都有格式": [CORRECT] * 4 + [WRONG_FMT] * 4,
    "B 全组都没格式": [CORRECT] * 4 + [WRONG] * 4,
    "C 错的一半有格式": [CORRECT] * 4 + [WRONG_FMT] * 2 + [WRONG] * 2,
    "D 全错、一半有格式": [WRONG_FMT] * 4 + [WRONG] * 4,
}


def main() -> int:
    for name, rewards in GROUPS.items():
        adv = group_advantage(rewards)
        mean = sum(rewards) / len(rewards)
        std = statistics.pstdev(rewards)
        print(f"\n{name}: mean={mean:.3f} std={std:.3f}")
        print("  reward :", " ".join(f"{r:>5.2f}" for r in rewards))
        print("  adv    :", " ".join(f"{a:>5.2f}" for a in adv))

    # A：全组都有格式分 → 和 B（全组都没格式）的 advantage 完全一样（平移不变）
    assert all(abs(a - b) < 1e-9 for a, b in zip(
        group_advantage(GROUPS["A 全组都有格式"]), group_advantage(GROUPS["B 全组都没格式"])
    ))

    # C：答错但格式对，比答错没格式的 advantage 高 0.2 左右（被奖励了「先写 boxed」）
    adv_c = group_advantage(GROUPS["C 错的一半有格式"])
    assert adv_c[4] > adv_c[6]

    # D：全错时纯粹在学格式 —— 内容完全不参与
    adv_d = group_advantage(GROUPS["D 全错、一半有格式"])
    assert adv_d[0] > 0 > adv_d[-1]

    print("\n结论：")
    print("- 格式分只有在组内**有差异**时才影响 advantage（A vs B 完全一样）；")
    print("- 有差异时，它把「答错但格式对」往正方向抬（C、D），这就是刷格式分的入口；")
    print("- 它还会增大 std，把答对/答错的主信号 advantage 一起缩小。")
    print("\n要盯的指标（训练日志/评测里都有）：")
    print("  1. format 均值涨、acc 不涨        → 在刷格式；")
    print("  2. ambiguous 变多 / 多个 boxed    → 多写答案骗格式分（已判 0，但要确认）；")
    print("  3. tool_calls 不涨、acc 不涨      → 工具没被用起来，不是 reward 的问题。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
