#!/usr/bin/env python3
"""从 verl 的 console 日志里抽训练曲线（Day 25）。

    python scripts/plot_training.py results/day24_grpo/grpo_train.log \
        --out results/day24_grpo/curves.png

日志每步一行：``step:12 - critic/score/mean:0.3 - ... - timing_s/step:118.2``，
这里按 ``float`` 只取需要的几个 key，画成 2×3 的图，同时在终端打印前后对比，
方便直接写进笔记和结果表。
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

STEP_RE = re.compile(r"step:(\d+) - (.*)$")
PAIR_RE = re.compile(r"([A-Za-z0-9_/]+):([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)")

# 英文标题：DejaVu 没有中文字形，中文会画成方块
BASE_METRICS = {
    "critic/score/mean": ("reward (T=1.0 sampling)", "reward（训练时 T=1.0）"),
    "response_length/mean": ("response length (tokens)", "回答长度"),
    "actor/kl_loss": ("KL in loss", "KL"),
    "actor/entropy": ("policy entropy", "策略熵"),
    "actor/grad_norm": ("gradient norm", "梯度范数"),
    "timing_s/step": ("seconds per step", "每步耗时"),
}

# 带工具的训练多了 agent_loop 的耗时指标。注意 `agent_loop/tool_calls/mean` 是
# **工具执行耗时（秒）**，不是调用次数（次数看 rollout dump，用 inspect_tool_rollout.py）。
TOOL_METRICS = {
    "critic/score/mean": ("reward (sampled)", "reward（采样）"),
    "response_length/mean": ("response length (tokens)", "回答长度"),
    "agent_loop/tool_calls/mean": ("time spent in tools (s)", "工具执行耗时"),
    "agent_loop/generate_sequences/mean": ("generation time (s)", "生成耗时"),
    "actor/entropy": ("policy entropy", "策略熵"),
    "actor/kl_loss": ("KL in loss", "KL"),
}

METRICS = {**BASE_METRICS, **TOOL_METRICS}


def parse(path: Path) -> dict[str, list[tuple[int, float]]]:
    """返回 {metric: [(step, value), ...]}。"""
    data: dict[str, list[tuple[int, float]]] = {name: [] for name in METRICS}
    for line in path.read_text(errors="replace").splitlines():
        match = STEP_RE.search(line)
        if not match:
            continue
        step = int(match.group(1))
        for key, value in PAIR_RE.findall(match.group(2)):
            if key in data:
                data[key].append((step, float(value)))
    return data


def pick_metrics(data: dict[str, list[tuple[int, float]]]) -> dict[str, tuple[str, str]]:
    """有 agent_loop 指标就画带工具的那套，否则用纯推理的那套。"""
    if data.get("agent_loop/tool_calls/mean"):
        return TOOL_METRICS
    return BASE_METRICS


def rolling(points: list[tuple[int, float]], window: int = 20):
    """滑动平均，便于看趋势（单步波动很大）。"""
    steps, values = zip(*points) if points else ([], [])
    smooth = []
    for index in range(len(values)):
        chunk = values[max(0, index - window + 1) : index + 1]
        smooth.append(sum(chunk) / len(chunk))
    return list(steps), list(values), smooth


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--out", type=Path, default=Path("curves.png"))
    parser.add_argument("--window", type=int, default=20)
    args = parser.parse_args()

    data = parse(args.log)
    if not data["critic/score/mean"]:
        print("没解析到 step 行，检查日志格式")
        return 1
    metrics = pick_metrics(data)

    figure, axes = plt.subplots(2, 3, figsize=(15, 7))
    for axis, (key, (title_en, _)) in zip(axes.flat, metrics.items()):
        points = data[key]
        if not points:
            axis.set_visible(False)
            continue
        steps, raw, smooth = rolling(points, args.window)
        axis.plot(steps, raw, color="lightsteelblue", linewidth=0.8, label="per step")
        axis.plot(steps, smooth, color="tab:blue", linewidth=1.6, label=f"{args.window}-step mean")
        axis.set_title(title_en)
        axis.set_xlabel("step")
        axis.grid(alpha=0.3)
    axes.flat[0].legend(loc="lower right", fontsize=8)
    figure.suptitle(f"GRPO training curves: {args.log.name}")
    figure.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, dpi=130)
    print(f"图已保存：{args.out}")

    # 前后对比（前 20 步 vs 后 20 步），直接抄进笔记
    print("\n指标                  前 20 步均值   后 20 步均值")
    for key, (_, title) in metrics.items():
        points = data[key]
        if len(points) < 40:
            continue
        head = sum(value for _, value in points[:20]) / 20
        tail = sum(value for _, value in points[-20:]) / 20
        print(f"{title:<22}{head:>10.4f}{tail:>13.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
