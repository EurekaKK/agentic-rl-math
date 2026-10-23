"""Day 10：从预训练日志里取出 loss，画训练曲线。

先把日志拉到本地：
    rsync -avP THZ:/home/zhangke/experiments/eureka/llm/logs/day10-pretrain.log data/
再运行：
    .venv/bin/python learn/day10_pretrain/plot_loss.py
"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LOG_PATH = ROOT / "data" / "day10-pretrain.log"
FIG_PATH = ROOT / "notes" / "figures" / "day10_loss.png"

# Epoch:[1/2](100/39695), loss: 7.5226, ...
LINE_RE = re.compile(r"Epoch:\[(\d+)/\d+\]\((\d+)/(\d+)\), loss: ([\d.]+)")


def parse_log(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """返回 (全局 step, loss, 每个 epoch 的步数)。全局 step = epoch 序号 × 每轮步数 + 本轮 step。"""
    steps, losses = [], []
    iters = 0
    for line in path.open():
        m = LINE_RE.search(line)
        if m is None:
            continue
        epoch, step, iters, loss = int(m[1]) - 1, int(m[2]), int(m[3]), float(m[4])
        steps.append(epoch * iters + step)
        losses.append(loss)
    return np.array(steps), np.array(losses), iters


def moving_average(x: np.ndarray, window: int) -> np.ndarray:
    """简单滑动平均，输出长度 len(x) - window + 1，对应窗口末尾的位置。"""
    return np.convolve(x, np.ones(window) / window, mode="valid")


def main() -> None:
    steps, losses, iters = parse_log(LOG_PATH)
    window = 20  # 日志每 100 步一条，20 条 = 2000 步
    smooth = moving_average(losses, window)

    plt.figure(figsize=(8, 4))
    plt.plot(steps, losses, alpha=0.3, lw=0.8, label="per-step loss (logged every 100 steps)")
    plt.plot(steps[window - 1 :], smooth, lw=2, label=f"moving average ({window} logs)")
    plt.axvline(iters, color="gray", ls="--", lw=1)
    plt.text(iters, plt.ylim()[1] * 0.95, " epoch 2", color="gray", va="top")
    plt.xlabel("step (micro-batch of 32)")
    plt.ylabel("loss")
    plt.title("MiniMind pretraining (hidden 768, 8 layers, 63.9M params)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG_PATH, dpi=120)
    print(f"曲线保存到 {FIG_PATH}")

    print(f"共 {len(losses)} 条日志，最后一条单步 loss {losses[-1]:.4f}")
    print(f"最后 2000 步（20 条）平均 loss {losses[-window:].mean():.4f}，标准差 {losses[-window:].std():.4f}")
    for e in (1, 2):
        mask = (steps > (e - 1) * iters) & (steps <= e * iters)
        print(f"epoch {e} 最后 2000 步平均 loss {losses[mask][-window:].mean():.4f}")


if __name__ == "__main__":
    main()
