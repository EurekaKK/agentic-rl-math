"""Day 5 补充：从二维旋转出发，彻底搞懂 RoPE 的数学。

把每个 raise NotImplementedError 换成你的实现，运行本文件自动检查：
    .venv/bin/python learn/day05_llama/rope_lab.py

全部通过后画图（图片保存到 notes/figures/）：
    .venv/bin/python learn/day05_llama/rope_lab.py --plot

路线：
    第 1 部分：二维旋转矩阵，证明「旋转后的内积只取决于角度差」
    第 2 部分：同一件事用复数来看，一行就能推完
    第 3 部分：高维 RoPE = 很多个二维旋转拼在一起，和 components.py 里的高效写法对上
"""

import ast
import inspect
import math
import sys
import textwrap
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from components import apply_rope, precompute_rope  # noqa: E402  你上午写的高效实现

# ----------------------------------------------------------------------
# 第 1 部分：二维旋转
# ----------------------------------------------------------------------


def rotation_matrix(angle):
    """返回把二维向量逆时针旋转 angle 弧度的 2×2 矩阵（float64 张量）。

    想一想：[1, 0] 转 angle 之后到哪里？[0, 1] 呢？这两个结果就是矩阵的两列。
    """
    c, s = math.cos(angle), math.sin(angle)
    return torch.tensor([[c, -s], [s, c]], dtype=torch.float64)

def relative_matrix(m, n, theta):
    """q 在位置 m 被转了 mθ，k 在位置 n 被转了 nθ。旋转后的内积可以写成 q @ M @ k。

    返回这个 2×2 矩阵 M。要求：**只调用一次 rotation_matrix**。

    推导提示：
    - 旋转后的内积 = (R(mθ) q) · (R(nθ) k) = qᵀ R(mθ)ᵀ R(nθ) k
    - 旋转矩阵的转置是什么？（转回去）
    - 先转 a 再转 b，等于一共转了多少？
    想清楚之后你会发现 M 只和 m - n 有关，这就是 RoPE 的全部秘密。
    """
    return rotation_matrix((n - m) * theta)


# ----------------------------------------------------------------------
# 第 2 部分：复数视角
# ----------------------------------------------------------------------


def rotate_complex(v, angle):
    """v: 形状 (2,) 的实数向量 [x, y]。用复数乘法把它旋转 angle 弧度，返回形状 (2,) 的实数向量。

    - 把 [x, y] 看成复数 z = x + iy（torch.complex）
    - 旋转 angle 就是乘以 e^(i·angle)（torch.polar 或 torch.exp(1j * angle)）
    - 结果再拆回 [实部, 虚部]
    不许调用 rotation_matrix。
    """
    v = torch.complex(v[0], v[1])
    v *= torch.exp(torch.tensor(1j * angle, dtype=torch.complex128))
    return torch.stack([v.real, v.imag])

def dot_via_complex(q, k):
    """q、k: 形状 (2,) 的实数向量。用复数算它们的内积，返回 Python float。

    提示：把 q、k 看成复数 zq、zk，内积 q·k 等于 zq × conj(zk) 的实部。
    （自己用 zq = a + bi、zk = c + di 展开验证一下）
    有了这一条，旋转后的内积 = Re(zq·e^(imθ) × conj(zk·e^(inθ))) = Re(zq × conj(zk) × e^(i(m-n)θ))，
    一眼就能看出只和 m - n 有关。
    """
    q = torch.complex(q[0], q[1])
    k = torch.complex(k[0], k[1])
    return (q * k.conj()).real.item()


# ----------------------------------------------------------------------
# 第 3 部分：高维 RoPE 就是分块的二维旋转
# ----------------------------------------------------------------------


def rope_matrix(m, head_dim, base=10000.0):
    """返回位置 m 的完整 RoPE 旋转矩阵，形状 (head_dim, head_dim)，float64。

    HuggingFace 的配对方式：第 j 维和第 j + head_dim/2 维组成一对（j = 0 … head_dim/2 - 1），
    这一对被旋转 m·θ_j 弧度，θ_j = base ** (-2j / head_dim)。

    做法：从全 0 矩阵开始，对每一对 (j, j + head_dim/2)，把 rotation_matrix(m·θ_j) 的 4 个元素
    填到矩阵对应的 4 个位置上：[j, j]、[j, j+h]、[j+h, j]、[j+h, j+h]（h = head_dim/2）。

    这个矩阵大部分元素是 0，所以实际实现里不会真的去构造它，而是用 x·cos + rotate_half(x)·sin。
    检查器会验证：你的矩阵乘以 x，和上午写的 apply_rope 结果完全一样。
    """
    rm = torch.zeros((head_dim, head_dim), dtype=torch.float64)
    h = head_dim // 2
    for i in range(h):
        thetai = base ** (-2 * i / head_dim)
        rotate = rotation_matrix(m * thetai)
        rm[i][i] = rotate[0][0]
        rm[i][i+h] = rotate[0][1]
        rm[i+h][i] = rotate[1][0]
        rm[i+h][i+h] = rotate[1][1]
    return rm

# ======================================================================
# 画图（已写好）
# ======================================================================


def make_figures():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(__file__).parent.parent.parent / "notes" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    d = 128

    # 图 1：不同维度对的「指针」转得有多快（角度对 2π 取模）
    fig, ax = plt.subplots(figsize=(9, 4))
    pos = torch.arange(0, 200, dtype=torch.float64)
    for j in (0, 4, 16, 32, 63):
        theta = 10000 ** (-2 * j / d)
        ax.plot(pos, (pos * theta) % (2 * math.pi), label=f"pair j={j}, period={2 * math.pi / theta:,.0f} tokens")
    ax.set_xlabel("position m")
    ax.set_ylabel("rotation angle m*theta_j  (mod 2pi)")
    ax.set_title("RoPE: each dimension pair is a clock hand with its own speed (head_dim=128, base=1e4)")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "rope_clock_hands.png", dpi=120)

    # 图 2：远程衰减。q = k = 全 1 向量，放在距离为 Δ 的两个位置上，看旋转后的 q·k 怎么随 Δ 变化
    fig, ax = plt.subplots(figsize=(9, 4))
    delta = torch.arange(0, 4000, dtype=torch.float64)
    for base in (1e4, 1e6):
        theta = base ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)
        # 每一对维度贡献 2·cos(Δθ_j)（q、k 每对都是 [1, 1]，内积 = 2cos），归一化到 Δ=0 时为 1
        score = (2 * torch.cos(delta[:, None] * theta[None, :])).sum(-1) / d
        ax.plot(delta, score, label=f"base={base:.0e}", linewidth=0.8)
    ax.set_xlabel("relative distance |m - n|")
    ax.set_ylabel("normalized q·k  (q = k = all ones)")
    ax.set_title("RoPE long-term decay: the same q and k score lower when far apart")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "rope_long_term_decay.png", dpi=120)
    print(f"图片已保存到 {out_dir}")


# ======================================================================
# 检查代码，不用改
# ======================================================================


def _body(fn):
    """取函数体的源码，不含 def 那一行和 docstring。"""
    node = ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0]
    body = node.body
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0].value, "value", None), str):
        body = body[1:]
    return "\n".join(ast.unparse(stmt) for stmt in body)


def _close(a, b, tol=1e-9):
    return torch.allclose(torch.as_tensor(a, dtype=torch.float64), torch.as_tensor(b, dtype=torch.float64), atol=tol)


def _check_rotation():
    R = rotation_matrix(0.7)
    assert isinstance(R, torch.Tensor) and R.shape == (2, 2), "应该返回 2×2 的张量"
    assert _close(rotation_matrix(0.0), torch.eye(2)), "转 0 度应该是单位矩阵"
    e1 = torch.tensor([1.0, 0.0], dtype=torch.float64)
    assert _close(R @ e1.to(R.dtype), [math.cos(0.7), math.sin(0.7)]), "[1, 0] 逆时针转 angle 应该到 [cos, sin]"
    assert _close(R.T @ R, torch.eye(2)), "旋转矩阵应该满足 Rᵀ R = I（转过去再转回来）"
    assert _close(rotation_matrix(0.3) @ rotation_matrix(0.5), rotation_matrix(0.8)), "先转 0.5 再转 0.3，应该等于转 0.8"


def _check_relative():
    relative_matrix(1, 0, 0.1)  # 还没实现时在这里抛 NotImplementedError，显示为「跳过」
    assert _body(relative_matrix).count("rotation_matrix(") == 1, "只能调用一次 rotation_matrix：先推导出 M 的闭式"
    torch.manual_seed(0)
    theta = 0.37
    for m, n in [(5, 2), (2, 5), (10, 10), (0, 7)]:
        q, k = torch.randn(2, dtype=torch.float64), torch.randn(2, dtype=torch.float64)
        expected = (rotation_matrix(m * theta) @ q) @ (rotation_matrix(n * theta) @ k)
        M = relative_matrix(m, n, theta)
        assert _close(q @ M @ k, expected), f"m={m}, n={n} 时 q @ M @ k 不等于旋转后的内积"
    assert _close(relative_matrix(5, 2, theta), relative_matrix(9, 6, theta)), "m - n 相同时 M 应该相同"


def _check_complex():
    rotate_complex(torch.zeros(2, dtype=torch.float64), 0.0)
    assert "rotation_matrix" not in _body(rotate_complex), "不许调用 rotation_matrix，用复数乘法"
    torch.manual_seed(0)
    for angle in (0.0, 0.7, -2.1, 3.5):
        v = torch.randn(2, dtype=torch.float64)
        out = rotate_complex(v, angle)
        assert out.shape == (2,) and not out.is_complex(), "应该返回形状 (2,) 的实数向量"
        assert _close(out, rotation_matrix(angle) @ v), f"angle={angle} 时复数旋转和矩阵旋转结果不一致"
    for _ in range(3):
        q, k = torch.randn(2, dtype=torch.float64), torch.randn(2, dtype=torch.float64)
        got = dot_via_complex(q, k)
        assert isinstance(got, float), "dot_via_complex 应该返回 Python float"
        assert math.isclose(got, (q @ k).item(), abs_tol=1e-9), "复数算出的内积和 q·k 不一致：是不是忘了取共轭？"


def _check_rope_matrix():
    d = 8
    for m in (0, 3, 11):
        R = rope_matrix(m, d)
        assert R.shape == (d, d), f"形状应该是 ({d}, {d})"
        assert _close(R.T @ R, torch.eye(d)), "RoPE 矩阵应该是正交矩阵（Rᵀ R = I）"
    assert _close(rope_matrix(0, d), torch.eye(d)), "位置 0 应该是单位矩阵"
    # 和上午的高效实现对上：x 放在位置 m，apply_rope 的结果应该等于 R_m @ x
    torch.manual_seed(0)
    L = 16
    cos, sin = precompute_rope(d, L)
    x = torch.randn(1, 1, L, d)
    fast = apply_rope(x, cos, sin)[0, 0].double()
    for m in (1, 5, 15):
        slow = rope_matrix(m, d) @ x[0, 0, m].double()
        assert _close(slow, fast[m], tol=1e-5), f"位置 {m}：rope_matrix @ x 和 apply_rope 的结果不一致，检查配对方式和频率"
    # 高维版本的相对位置性质：R_mᵀ R_n 只和 n - m 有关
    assert _close(rope_matrix(5, d).T @ rope_matrix(2, d), rope_matrix(9, d).T @ rope_matrix(6, d)), "R_mᵀ R_n 应该只和 m - n 有关"
    assert _close(rope_matrix(2, d).T @ rope_matrix(9, d), rope_matrix(7, d)), "R_2ᵀ R_9 应该等于 R_7"


CHECKS = [
    ("第 1 部分  二维旋转矩阵", _check_rotation),
    ("第 1 部分  相对位置矩阵 M", _check_relative),
    ("第 2 部分  复数旋转与复数内积", _check_complex),
    ("第 3 部分  高维 RoPE 矩阵", _check_rope_matrix),
]


def main():
    counts = {"通过": 0, "失败": 0, "跳过": 0}
    for name, check in CHECKS:
        try:
            check()
            status, msg = "通过", ""
        except NotImplementedError:
            status, msg = "跳过", ""
        except AssertionError as e:
            status, msg = "失败", str(e)
        except Exception as e:
            status, msg = "失败", f"运行出错：{type(e).__name__}: {e}"
        counts[status] += 1
        print(f"[{status}] {name}")
        if msg:
            print(f"      {msg}")
    print(f"\n通过 {counts['通过']}，失败 {counts['失败']}，跳过 {counts['跳过']}（共 {len(CHECKS)} 项）")


if __name__ == "__main__":
    make_figures() if "--plot" in sys.argv else main()
