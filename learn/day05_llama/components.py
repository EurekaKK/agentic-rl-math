"""Day 5：LLaMA / Qwen 相对 GPT 的三处改动——RMSNorm、RoPE、SwiGLU。

把每个 raise NotImplementedError 换成你的实现，然后运行本文件自动检查：
    .venv/bin/python learn/day05_llama/components.py

全部通过后，运行对比实验（Day 4 的 GPT vs 换上这三个组件的 LLaMA 风格模型）：
    .venv/bin/python learn/day05_llama/compare.py
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------
# 练习 1：RMSNorm
# ----------------------------------------------------------------------


class RMSNorm(nn.Module):
    """RMSNorm(x) = x / sqrt(mean(x²) + eps) * weight

    和 LayerNorm 比：不减均值，没有 bias，只有一个可学习的缩放参数 weight（初始化为全 1）。
    mean 在最后一维（channel 维）上求。
    """

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        # 保存 eps，创建可学习参数 self.weight（nn.Parameter，形状 (dim,)，初始化为 1）
        self.eps = eps
        self.weight = nn.Parameter(torch.ones((dim, ))) # gamma

    def forward(self, x):
        # x 的形状是 (..., dim)，输出形状不变
        x = x / torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return x * self.weight


# ----------------------------------------------------------------------
# 练习 2：RoPE（旋转位置编码，HuggingFace / Qwen 的写法）
# ----------------------------------------------------------------------


def precompute_rope(head_dim, max_len, base=10000.0):
    """预先算好每个位置、每个维度要用的 cos 和 sin，返回 (cos, sin)，形状都是 (max_len, head_dim)。

    1. 频率：θ_i = base ** (-2i / head_dim)，i = 0, 1, ..., head_dim/2 - 1，共 head_dim/2 个
    2. 角度：位置 m 在第 i 个频率上的角度是 m * θ_i，得到 (max_len, head_dim/2) 的矩阵（外积）
    3. 把角度矩阵在最后一维上复制一份拼起来，变成 (max_len, head_dim)：
       前一半和后一半用同样的角度（这是 HuggingFace 的约定，配合下面的 rotate_half）
    4. 分别取 cos 和 sin
    """
    i_2 = torch.arange(0, head_dim, 2).float()
    theta = base ** (-i_2 / head_dim)
    angle = torch.outer(torch.arange(max_len).float(), theta)
    angle = torch.cat([angle, angle], dim = -1)
    return torch.cos(angle), torch.sin(angle)


def rotate_half(x):
    """把最后一维切成前后两半 x1、x2，返回 cat(-x2, x1)。"""
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return torch.cat([-x2, x1], dim = -1)


def apply_rope(x, cos, sin):
    """x: (B, H, T, head_dim)，cos、sin: (T, head_dim)。返回旋转后的 x，形状不变。

    公式：x * cos + rotate_half(x) * sin
    想一想：cos 的形状 (T, head_dim) 怎么和 x 的 (B, H, T, head_dim) 广播？
    第 j 维和第 j + head_dim/2 维组成一对，被同一个角度旋转。
    """
    return x * cos + rotate_half(x) * sin


# ----------------------------------------------------------------------
# 练习 3：SwiGLU 前馈网络
# ----------------------------------------------------------------------


class SwiGLU(nn.Module):
    """SwiGLU(x) = down_proj( silu(gate_proj(x)) * up_proj(x) )

    三个线性层都不带 bias（命名和 Qwen 的源码一致）：
    - gate_proj：dim → hidden_dim，经过 SiLU 激活后作为「门」
    - up_proj：  dim → hidden_dim
    - down_proj：hidden_dim → dim
    「*」是逐元素相乘。SiLU 用 F.silu。
    """

    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        # 三个线性层 + 一个 nn.Dropout(dropout)（作用在 down_proj 之后）
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.down_proj(self.up_proj(x) * F.silu(self.gate_proj(x))))


# ======================================================================
# 检查代码，不用改
# ======================================================================


def _check_device(run):
    try:
        run()
    except RuntimeError as e:
        if "device" in str(e):
            raise AssertionError("输入不在 CPU 上时报设备不一致：新建的张量要放到和输入相同的设备上") from None
        raise


def _check_rmsnorm():
    torch.manual_seed(0)
    norm = RMSNorm(16)
    params = dict(norm.named_parameters())
    assert list(params) == ["weight"], f"应该只有一个参数 weight，实际是 {list(params)}"
    assert torch.equal(norm.weight.data, torch.ones(16)), "weight 应该初始化为全 1"
    x = torch.randn(2, 5, 16) * 3 + 2  # 均值不为 0，能区分 RMSNorm 和 LayerNorm
    ref = nn.RMSNorm(16, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(16))
        ref.weight.copy_(norm.weight)
    out = norm(x)
    assert out.shape == x.shape, f"输出形状 {tuple(out.shape)}，应该和输入一样 {tuple(x.shape)}"
    assert torch.allclose(out, ref(x), atol=1e-5), "结果和 nn.RMSNorm 不一致：是不是减了均值，或者 mean 的维度不对？"


def _check_rope():
    hd, L = 8, 16
    cos, sin = precompute_rope(hd, L)
    assert cos.shape == sin.shape == (L, hd), f"cos、sin 的形状应该是 ({L}, {hd})，实际是 {tuple(cos.shape)}"
    assert torch.allclose(cos[0], torch.ones(hd)) and torch.allclose(sin[0], torch.zeros(hd)), "位置 0 的角度应该全是 0"
    # 频率：第 0 对的角度是 m × 1，第 1 对是 m × base^(-2/hd)
    m = 3
    assert math.isclose(cos[m, 0].item(), math.cos(m), abs_tol=1e-5), "第 0 维的频率应该是 θ_0 = 1"
    assert math.isclose(cos[m, 1].item(), math.cos(m * 10000 ** (-2 / hd)), abs_tol=1e-5), "第 1 维的频率不对"
    assert torch.allclose(cos[:, : hd // 2], cos[:, hd // 2 :]), "前一半和后一半的角度应该相同"

    x = torch.randn(2, 3, L, hd)
    r = rotate_half(x)
    assert r.shape == x.shape, "rotate_half 不应该改变形状"
    assert torch.equal(r[..., : hd // 2], -x[..., hd // 2 :]) and torch.equal(r[..., hd // 2 :], x[..., : hd // 2]), (
        "rotate_half 应该返回 cat(-x2, x1)"
    )

    out = apply_rope(x, cos, sin)
    assert out.shape == x.shape, f"apply_rope 输出形状 {tuple(out.shape)}，应该是 {tuple(x.shape)}"
    assert torch.allclose(out[:, :, 0], x[:, :, 0], atol=1e-6), "位置 0 不应该被旋转"
    assert torch.allclose(out.norm(dim=-1), x.norm(dim=-1), atol=1e-4), "旋转不应该改变向量的长度"

    # RoPE 最重要的性质：旋转后的 q·k 只取决于两者的相对位置 m - n
    q = torch.randn(hd)
    k = torch.randn(hd)
    seq_q = q.expand(1, 1, L, hd)
    seq_k = k.expand(1, 1, L, hd)
    rq, rk = apply_rope(seq_q, cos, sin)[0, 0], apply_rope(seq_k, cos, sin)[0, 0]
    d1 = (rq[5] * rk[2]).sum()  # m - n = 3
    d2 = (rq[9] * rk[6]).sum()  # m - n = 3
    d3 = (rq[9] * rk[2]).sum()  # m - n = 7
    assert torch.allclose(d1, d2, atol=1e-4), "相对位置相同（5-2 和 9-6），旋转后的 q·k 应该相等"
    assert not torch.allclose(d1, d3, atol=1e-4), "相对位置不同时，q·k 不应该相等"
    _check_device(lambda: apply_rope(torch.randn(1, 1, L, hd, device="meta"), *(t.to("meta") for t in (cos, sin))))


def _check_swiglu():
    torch.manual_seed(0)
    ffn = SwiGLU(16, 40).eval()
    for name, shape in [("gate_proj", (40, 16)), ("up_proj", (40, 16)), ("down_proj", (16, 40))]:
        layer = getattr(ffn, name, None)
        assert isinstance(layer, nn.Linear), f"需要一个叫 {name} 的 nn.Linear"
        assert layer.bias is None, f"{name} 不应该带 bias"
        assert layer.weight.shape == shape, f"{name} 的权重形状应该是 {shape}，实际是 {tuple(layer.weight.shape)}"
    assert any(isinstance(m, nn.Dropout) for m in ffn.modules()), "需要一个 nn.Dropout，作用在 down_proj 之后"
    drop = SwiGLU(16, 40, dropout=0.5).train()
    x = torch.randn(2, 5, 16)
    assert not torch.equal(drop(x), drop(x)), "dropout=0.5 时训练模式下两次输出应该不同：Dropout 加到 forward 里了吗？"
    out = ffn(x)
    assert out.shape == (2, 5, 16), f"输出形状 {tuple(out.shape)}，应该是 (2, 5, 16)"
    with torch.no_grad():
        g = ffn.gate_proj(x)
        ref = ffn.down_proj(g * torch.sigmoid(g) * ffn.up_proj(x))  # SiLU(z) = z · sigmoid(z)
    assert torch.allclose(out, ref, atol=1e-5), "数值不对：门（SiLU）应该作用在 gate_proj 上，再和 up_proj 逐元素相乘"


CHECKS = [
    ("练习 1  RMSNorm", _check_rmsnorm),
    ("练习 2  RoPE", _check_rope),
    ("练习 3  SwiGLU", _check_swiglu),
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
    main()
