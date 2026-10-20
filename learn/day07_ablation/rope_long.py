"""Day 7 补课：RoPE 的频率、base，以及怎么把上下文变长。

背景：模型在长度 L_train 上训练，推理时想用到更长的 L_test。
每对维度 i 的频率 θ_i = base^(-2i/d)，位置 m 处的旋转角度是 m·θ_i。

写完下面 4 个函数（把 raise NotImplementedError 换成你的实现），然后运行：
    .venv/bin/python learn/day07_ablation/rope_long.py
"""

import math

import torch


def rope_periods(head_dim, base):
    """每对维度转一整圈需要多少个 token，返回长度为 head_dim // 2 的张量，第 0 对是最高频。"""
    i_2 = torch.arange(0, head_dim, 2).float()
    thetai = base ** (-i_2 / head_dim)
    return 2 * torch.pi / thetai

def unfinished_pairs(head_dim, base, train_len):
    """训练长度内，有多少对维度连一整圈都没转完（周期 > train_len）。返回 int。"""
    periods = rope_periods(head_dim, base)
    return (periods > train_len).sum().item()


def interpolate_positions(positions, train_len, test_len):
    """位置插值（Position Interpolation）：把 [0, test_len) 的位置等比例压缩回 [0, train_len)。"""
    return positions * (train_len / test_len)


def ntk_base(base, head_dim, scale):
    """NTK-aware 缩放：算出新的 base，使得
    - 第 0 对（最高频）的频率不变；
    - 最后一对（最低频）的频率变成原来的 1/scale，也就是对它做了 scale 倍的位置插值。
    提示：先写出最后一对的频率公式，再解方程。
    """
    # base' = base * s ^ (d / (d-2))
    return base * scale ** (head_dim / (head_dim - 2))


# ======================================================================
# 检查和演示，不用改
# ======================================================================

D, L_TRAIN, L_TEST = 128, 4096, 32768


def _close(a, b, rel=1e-4):
    return abs(a - b) <= rel * abs(b)


def check():
    p = rope_periods(D, 1e4)
    assert p.shape == (D // 2,), f"周期的形状应该是 ({D // 2},)，实际 {tuple(p.shape)}"
    assert _close(p[0].item(), 2 * math.pi), f"第 0 对的周期应该是 2π ≈ 6.283，实际 {p[0].item():.3f}"
    assert _close(p[-1].item(), 54410.14), f"base=1e4 时最后一对的周期应该约 5.44 万，实际 {p[-1].item():.0f}"
    assert _close(rope_periods(D, 1e6)[-1].item(), 5063255.8), "base=1e6 时最后一对的周期不对"

    assert unfinished_pairs(D, 1e4, L_TRAIN) == 18, f"base=1e4、训练长度 4096 时应该有 18 对，实际 {unfinished_pairs(D, 1e4, L_TRAIN)}"
    assert unfinished_pairs(D, 1e6, L_TRAIN) == 33, "base=1e6、训练长度 4096 时的对数不对"

    pos = interpolate_positions(torch.arange(L_TEST).float(), L_TRAIN, L_TEST)
    assert pos.max().item() < L_TRAIN, "插值后的位置应该全部落在 [0, train_len) 里"
    assert _close(pos[8].item(), 1.0), "压缩 8 倍时，原来的位置 8 应该变成 1"

    b = ntk_base(1e4, D, 8)
    th = lambda base, i: base ** (-2 * i / D)  # noqa: E731
    assert _close(th(b, 0), 1.0), "最高频的频率应该不变"
    assert _close(th(b, D // 2 - 1), th(1e4, D // 2 - 1) / 8), "最低频的频率应该变成原来的 1/8"
    print("4 个函数全部通过 ✓\n")


def demo():
    s = L_TEST / L_TRAIN
    print(f"训练长度 {L_TRAIN}，推理长度 {L_TEST}（{s:.0f} 倍），head_dim={D}，base=1e4\n")
    th = lambda base: base ** (-2 * torch.arange(D // 2) / D)  # noqa: E731
    th0 = th(1e4)
    methods = {
        "直接外推": (th0, 1.0),
        "位置插值 PI": (th0, 1 / s),
        "NTK-aware": (th(ntk_base(1e4, D, s)), 1.0),
    }
    seen = (L_TRAIN - 1) * th0[-1].item()
    print(f"训练时最低频那一对见过的最大角度：{seen:.3f} 弧度\n")
    print(f"{'方法':<12}{'最低频对的最大角度':>18}{'超出训练范围?':>14}{'最高频对每个 token 转多少':>24}")
    for name, (theta, pos_scale) in methods.items():
        max_angle = (L_TEST - 1) * pos_scale * theta[-1].item()
        step = pos_scale * theta[0].item()
        print(f"{name:<12}{max_angle:>18.3f}{('是' if max_angle > seen * 1.001 else '否'):>14}{step:>22.3f} 弧度")
    print("\n回答 notes/day07.md 里的问题：三种方法各自的问题是什么？")


if __name__ == "__main__":
    check()
    demo()
