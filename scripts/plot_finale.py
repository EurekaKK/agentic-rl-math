#!/usr/bin/env python3
"""生成项目核心结果的四张可视化图表（输出到 notes/figures/）。

用法::
    .venv/bin/python scripts/plot_finale.py

产出：
1. notes/figures/pareto_ecost.png          -- E-cost 帕累托前沿 + 初始策略吸引子 + MOPD 融合点（GSM8K / MATH-500）
2. notes/figures/interface_tax_scaling.png -- MATH-500 接口税 2×2 拆解 + 1.7B vs 4B 跨规模验证
3. notes/figures/zero_var_deadlock.png     -- GRPO 零方差死锁探针（T=0.7/p=0.8 vs T=1.0/p=1.0 vs T=1.15/p=1.0）
4. notes/figures/mopd_fusion.png           -- 双教师 MOPD 融合效果对比（三榜+easy无冗余）与 40 步在线收敛曲线
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parents[1] / "notes" / "figures"

# 统一干净的学术图表风格
plt.rcParams.update(
    {
        "figure.dpi": 180,
        "savefig.dpi": 200,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
    }
)


def plot_pareto_ecost() -> Path:
    """图 1：E-cost 帕累托前沿 + 初始策略吸引子（GSM8K & MATH-500，全 tok2048 同口径）。"""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9), constrained_layout=True)

    # (calls, acc, label, dx, dy)
    gsm_default = [
        (1.06, 46.7, "Base ReAct\n(46.7%)", -0.14, 2.2),
        (0.84, 63.7, "E7 w=0.05", 0.03, -2.2),
        (0.81, 68.7, "E8 w=0.20\n(68.7%)", 0.03, -1.6),
        (0.80, 72.7, "C w=1.00\n(72.7%)", 0.03, 0.8),
        (0.51, 73.2, "E-cost d=0.3\n(73.2%, must 99.5%)", -0.02, -6.2),
        (0.25, 73.0, "E-cost d=0.5\n(73.0%, -69% calls)", -0.04, -5.8),
    ]
    gsm_cotfirst = [
        (0.46, 74.9, "Base + cot_first (74.9%)", 0.03, 0.5),
        (0.06, 77.7, "cot_first d=0.2 (77.7%)", -0.02, -2.8),
        (0.09, 77.9, "cot_first d=0.05 (77.9%)", 0.03, 1.5),
    ]

    math_default = [
        (1.31, 39.4, "Base ReAct\n(39.4%)", -0.22, 1.8),
        (1.11, 47.8, "E7 w=0.05", -0.04, -3.0),
        (0.96, 52.8, "E8 w=0.20\n(52.8%)", 0.04, -2.5),
        (1.00, 53.0, "C w=1.00\n(53.0%)", 0.04, 1.0),
        (0.73, 56.0, "E-cost d=0.3\n(56.0%)", -0.05, -3.6),
        (0.49, 57.2, "E-cost d=0.5\n(57.2%, -49% calls)", 0.03, 1.4),
    ]
    math_cotfirst = [
        (0.51, 52.2, "Base + cot_first\n(52.2%)", 0.04, -2.6),
        (0.11, 59.2, "cot_first d=0.2\n(59.2%)", -0.07, -4.5),
        (0.15, 60.4, "cot_first d=0.05 (60.4%)", 0.03, 1.3),
    ]

    configs = [
        (
            axes[0],
            "GSM8K (n=1319, tok2048)",
            gsm_default,
            gsm_cotfirst,
            (0.09, 73.5, "MOPD 40-step\n(73.5%, must 100%,\neasy 0% call)", 0.02, -14.5),
            78.2,
            "Base Pure CoT (78.2%)",
            (0.0, 1.22),
            (43, 83.5),
        ),
        (
            axes[1],
            "MATH-500 (n=500, tok2048)",
            math_default,
            math_cotfirst,
            (0.07, 57.6, "MOPD 40-step\n(57.6%, must 100%)", 0.02, -9.8),
            64.2,
            "Base Pure CoT (64.2%)",
            (0.0, 1.48),
            (36, 69.5),
        ),
    ]

    for ax, title, def_pts, cf_pts, mopd_pt, cot_y, cot_label, xlim, ylim in configs:
        # Pure CoT ceiling line
        ax.axhline(cot_y, color="#555555", linestyle=":", linewidth=1.4, label=cot_label)

        # Default ReAct + E-cost Pareto trajectory (E8 -> d03 -> d05 highlighted)
        bx, by = [p[0] for p in def_pts], [p[1] for p in def_pts]
        ax.scatter(bx[:4], by[:4], color="#6C8EBF", s=58, zorder=4, label="Default ReAct / Family Penalty")
        ax.plot([def_pts[2][0], def_pts[4][0], def_pts[5][0]], [def_pts[2][1], def_pts[4][1], def_pts[5][1]],
                color="#D95F02", linewidth=2.3, marker="o", markersize=8, zorder=5,
                label="E-cost Pareto (W=0: E8 -> d=0.3 -> d=0.5)")

        # cot_first basin trajectory
        cx, cy = [p[0] for p in cf_pts], [p[1] for p in cf_pts]
        ax.plot([cf_pts[0][0], cf_pts[1][0]], [cf_pts[0][1], cf_pts[1][1]], color="#1B9E77", linestyle="--", linewidth=1.6, zorder=4)
        ax.plot([cf_pts[0][0], cf_pts[2][0]], [cf_pts[0][1], cf_pts[2][1]], color="#1B9E77", linestyle="-", linewidth=2.0, zorder=4)
        ax.scatter(cx, cy, color="#1B9E77", marker="D", s=62, zorder=6, label="cot_first Basin (Base -> d=0.2 / d=0.05)")

        # MOPD dual-teacher fusion star
        mx, my, mlbl, mdx, mdy = mopd_pt
        ax.scatter([mx], [my], color="#C81D25", edgecolor="#222222", linewidth=0.9, marker="*", s=210, zorder=8,
                   label="Dual-Teacher MOPD (musttool 100%, avg 77.0%)")
        ax.annotate(mlbl, (mx, my), xytext=(mx + mdx, my + mdy), fontsize=8.0, fontweight="bold", color="#9E131A",
                    arrowprops={"arrowstyle": "->", "color": "#C81D25", "lw": 1.0})

        for x, y, lbl, dx, dy in def_pts + cf_pts:
            ax.annotate(lbl, (x, y), xytext=(x + dx, y + dy), fontsize=7.6, color="#222222")

        ax.set_title(title)
        ax.set_xlabel("Avg. Tool Calls per Problem (Lower = Lower Latency/Cost)")
        ax.set_ylabel("Accuracy (%)")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle("Cost-Aware Tool RL (E-cost), Policy Basins & Dual-Teacher MOPD (Qwen3-1.7B)", fontsize=12.3, fontweight="bold")
    out = OUT_DIR / "pareto_ecost.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_interface_tax_scaling() -> Path:
    """图 2：左图 1.7B MATH-500 2×2 接口税拆解；右图 1.7B vs 4B 跨规模接口税对比。"""
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6), constrained_layout=True)

    # Left: 2x2 heatmap on same step140 weights (MATH-500 @ tok2048)
    ax = axes[0]
    matrix = np.array([[66.2, 61.8], [61.8, 56.6]])
    im = ax.imshow(matrix, cmap="YlGnBu", vmin=53, vmax=68)
    ax.set_xticks([0, 1], ["No Tool Schema\n(tools=None)", "With Tool Schema\n(tools=[python])"])
    ax.set_yticks([0, 1], ["Clean CoT\nSystem Prompt", "Tool-Mentioning\nPrompt (cot_first)"])
    deltas = [["Baseline\n(0.0)", "-4.4 pts"], ["-4.4 pts", "-9.6 pts\n(additive)"]]
    for i in range(2):
        for j in range(2):
            val = matrix[i, j]
            color = "white" if val > 62 else "#111111"
            ax.text(j, i, f"{val:.1f}%\n{deltas[i][j]}", ha="center", va="center",
                    fontsize=10.5, fontweight="bold", color=color)
    ax.grid(False)
    ax.set_title("2x2 Interface Tax Decomposition\n(Same Qwen3-1.7B Weights, MATH-500 @2048)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Accuracy (%)")

    # Right: 1.7B vs 4B cross-scale eval-only (MATH-500 @ tok2048)
    ax2 = axes[1]
    models = ["Qwen3-1.7B\n(Base)", "Qwen3-4B\n(Base, 2.4x params)"]
    pure_cot = [64.2, 73.0]
    cot_first = [52.2, 67.4]
    x = np.arange(len(models))
    w = 0.34
    b1 = ax2.bar(x - w / 2, pure_cot, width=w, color="#4C78A8", label="Pure CoT (No Tool)")
    b2 = ax2.bar(x + w / 2, cot_first, width=w, color="#F58518", label="cot_first (With Tool Schema)")

    for bar in b1:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                 f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    for bar in b2:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                 f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    # Annotate tax arrows
    for idx, (c, t) in enumerate(zip(pure_cot, cot_first)):
        ax2.annotate(
            f"Tax: {t - c:.1f} pts",
            xy=(idx + w / 2, t + 4.2),
            xytext=(idx, max(c, t) + 6.5),
            ha="center",
            fontsize=9.5,
            fontweight="bold",
            color="#B22222",
            arrowprops={"arrowstyle": "->", "color": "#B22222", "lw": 1.3},
        )

    ax2.set_xticks(x, models)
    ax2.set_ylim(0, 86)
    ax2.set_ylabel("MATH-500 Accuracy (%)")
    ax2.set_title("Cross-Scale Interface Tax (Eval-Only, MATH-500)\nScaling 2.4x Halves Tax (-12.0 -> -5.6), Still Present")
    ax2.legend(loc="lower right", frameon=True, facecolor="white")

    out = OUT_DIR / "interface_tax_scaling.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_zero_var_deadlock() -> Path:
    """图 3：GRPO 零方差死锁探针对比（e8_step100, easy n=20, G=8）。"""
    fig, ax = plt.subplots(figsize=(8.6, 4.4), constrained_layout=True)

    configs = [
        "Old Training Config\nT=0.7, top_p=0.8",
        "Unlocked Exploration\nT=1.0, top_p=1.0",
        "Higher Temp\nT=1.15, top_p=1.0",
    ]
    all_call_deadlock = [100.0, 10.0, 15.0]
    mixed_grad = [0.0, 90.0, 85.0]
    hard_call_rate = [100.0, 98.8, 98.8]

    x = np.arange(len(configs))
    w = 0.26
    b1 = ax.bar(x - w, all_call_deadlock, width=w, color="#E45756", label="easy: 8/8 All-Call Deadlock (std=0, Zero Grad)")
    b2 = ax.bar(x, mixed_grad, width=w, color="#54A24B", label="easy: Mixed Groups 1..7/8 (Valid GRPO Signal)")
    b3 = ax.bar(x + w, hard_call_rate, width=w, color="#4C78A8", label="hard(all): Overall Tool Call Rate (Preserved)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.6, f"{h:.1f}%",
                    ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(x, configs)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("GRPO Zero-Variance Deadlock Probe (e8_step100, G=8)\nWhy 20x Penalty Failed vs. Unlocking Sampling Tail")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=True, facecolor="white")

    out = OUT_DIR / "zero_var_deadlock.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _parse_mopd_log() -> tuple[list[int], list[float], list[float], list[float]]:
    """从训练日志解析 40 步 MOPD 的 tool/math 在线调用与准确率曲线；日志不存在时回退内嵌实测序列。"""
    log_path = Path(__file__).resolve().parents[1] / "results" / "mopd_qwen3_1_7b" / "logs" / "auto_mopd_qwen3_1_7b.log"
    steps, math_calls, tool_calls, tool_acc = [], [], [], []
    pat = re.compile(
        r"step\s+(\d+)/40.*\|\s+math:\s+loss=[\d.-]+\s+calls=([\d.]+)\s+acc=\s*(\d+)%\s+\|\s+tool:\s+loss=[\d.-]+\s+calls=([\d.]+)\s+acc=\s*(\d+)%"
    )
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = pat.search(line)
            if m:
                steps.append(int(m.group(1)))
                math_calls.append(float(m.group(2)))
                tool_calls.append(float(m.group(4)))
                tool_acc.append(float(m.group(5)))
    if not steps:
        raise FileNotFoundError(f"未找到 MOPD 训练日志：{log_path}")
    return steps, math_calls, tool_calls, tool_acc


def plot_mopd_fusion() -> Path:
    """图 4：左图双教师 vs MOPD 全维度对比；右图 40 步双教师 MOPD 在线收敛曲线。"""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8), constrained_layout=True)

    # Left: grouped bars comparing Teacher A, Teacher B, and MOPD
    ax = axes[0]
    metrics = ["musttool\n(n=200)", "easy\nNo-Call Rate", "GSM8K\n(n=1319)", "MATH-500\n(n=500)", "3-Bench\nMacro Avg"]
    t_tool = [97.0, 0.0, 73.0, 57.2, 75.7]
    t_math = [70.5, 100.0, 77.9, 60.4, 69.6]
    mopd = [100.0, 100.0, 73.5, 57.6, 77.0]

    x = np.arange(len(metrics))
    w = 0.25
    b1 = ax.bar(x - w, t_tool, width=w, color="#D95F02", alpha=0.9, label="Teacher A: ecost_d05 (default)")
    b2 = ax.bar(x, t_math, width=w, color="#1B9E77", alpha=0.9, label="Teacher B: cotfirst_d005 (cot_first)")
    b3 = ax.bar(x + w, mopd, width=w, color="#C81D25", alpha=0.95, edgecolor="#222222", linewidth=0.7,
                label="MOPD Student (40 steps, 18 min)")

    for bars, fw in ((b1, "normal"), (b2, "normal"), (b3, "bold")):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=7.0, fontweight=fw)

    ax.set_xticks(x, metrics)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Score / Rate (%)")
    ax.set_title("Dual-Teacher Basin Fusion (Eval @ tok2048)\nMOPD Hits 100% musttool + 0% easy Call + #1 Macro Avg")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1, fontsize=8.0, frameon=True, facecolor="white")

    # Right: 40-step online dynamics from auto_mopd_qwen3_1_7b.log
    ax2 = axes[1]
    steps, math_calls, tool_calls, tool_acc = _parse_mopd_log()

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)

    l1 = ax2.plot(steps, tool_calls, color="#D95F02", linewidth=2.0, marker="o", markersize=3.5,
                  label="tool_pool avg calls (target ~1.0)")
    l2 = ax2.plot(steps, math_calls, color="#1B9E77", linewidth=2.0, marker="s", markersize=3.5,
                  label="math_pool avg calls (low-call)")
    l3 = ax2_r.plot(steps, tool_acc, color="#4C78A8", linewidth=1.8, linestyle="--", alpha=0.85,
                    label="tool_pool online acc (%)")

    # Highlight 16 consecutive 100% steps (step 25..40)
    ax2.axvspan(25, 40, color="#E8F5E9", alpha=0.55, zorder=0)
    ax2.text(32.5, 1.68, "Steps 25–40:\n16/16 tool acc=100%\ncalls=1.00, easy=0/5",
             ha="center", va="top", fontsize=8.0, fontweight="bold", color="#1B5E20",
             bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#81C784", "alpha": 0.9})

    ax2.set_xlim(0.5, 40.5)
    ax2.set_ylim(-0.05, 1.92)
    ax2_r.set_ylim(0, 112)
    ax2.set_xlabel("MOPD Training Step (BS=16: 8 math + 8 tool, LR=2e-5)")
    ax2.set_ylabel("Avg. Tool Calls per Sample")
    ax2_r.set_ylabel("tool_pool Online Accuracy (%)", color="#4C78A8")
    ax2_r.tick_params(axis="y", labelcolor="#4C78A8")
    ax2.set_title("40-Step Cross-Prompt On-Policy Distillation Dynamics\nRapid Bifurcation on RTX 4090 (18 min, <1 CNY)")

    lines = l1 + l2 + l3
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=7.8,
               frameon=True, facecolor="white")

    out = OUT_DIR / "mopd_fusion.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fn in (plot_pareto_ecost, plot_interface_tax_scaling, plot_zero_var_deadlock, plot_mopd_fusion):
        path = fn()
        print(f"generated: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
