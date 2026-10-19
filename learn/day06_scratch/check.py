"""Day 6 检查器：只测行为，不看实现。

在同目录的 model.py 里从零写出下面三个类（构造参数按这个顺序）：

    CausalSelfAttention(n_embd, n_head, block_size, dropout)   # 批量写法，不要用 Day 4 的 Head 列表
    FeedForward(n_embd, dropout)
    Block(n_embd, n_head, block_size, dropout)                 # Pre-Norm + 残差（LayerNorm 或 RMSNorm 都行）

forward(x) 输入 (B, T, C)，输出 (B, T, C)，T 可以小于 block_size。

加做 RoPE：再写两个函数，然后在 CausalSelfAttention 里接上（只作用在 q、k 上）：

    precompute_rope(head_size, max_len, base=10000) -> (cos, sin)   # 第 0 维是位置，形状自己定
    apply_rope(x, cos, sin) -> 和 x 同形状                           # x: (B, n_head, T, head_size)，cos/sin 已截成前 T 个位置

写了这两个函数，检查器就会测 RoPE 本身，并要求注意力用上它。

运行：.venv/bin/python learn/day06_scratch/check.py
"""

import torch
import torch.nn as nn

import model

C, H, BS = 32, 4, 16


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def check_shape(m, name):
    for T in (BS, 7, 1):
        out = m(torch.randn(3, T, C))
        assert out.shape == (3, T, C), f"{name}: T={T} 时输出形状 {tuple(out.shape)}，应该是 (3, {T}, {C})"


def check_causal(m, name):
    """改动 t 之后的输入，t 及之前的输出不应该变；改动 0 号位置，最后一个位置的输出应该变。"""
    x = torch.randn(2, BS, C)
    out = m(x)
    for t in (0, 5, BS - 2):
        x2 = x.clone()
        x2[:, t + 1:] = torch.randn_like(x2[:, t + 1:])
        assert torch.allclose(m(x2)[:, :t + 1], out[:, :t + 1], atol=1e-5), \
            f"{name}: 改了位置 {t} 之后的输入，前面的输出变了，看看因果遮罩，以及拆头时的 view/transpose"
    x3 = x.clone()
    x3[:, 0] = torch.randn_like(x3[:, 0])
    assert not torch.allclose(m(x3)[:, -1], out[:, -1], atol=1e-5), \
        f"{name}: 最后一个位置完全看不到第 0 个位置，遮罩遮多了"


def check_batch_independent(m, name):
    x = torch.randn(4, BS, C)
    out = m(x)
    x2 = x.clone()
    x2[1:] = torch.randn_like(x2[1:])
    assert torch.allclose(m(x2)[0], out[0], atol=1e-5), f"{name}: 不同样本之间互相影响了，检查 reshape 是否把 batch 维搅乱"


def check_device(m_cls, args, name):
    try:
        m_cls(*args).to("meta")(torch.randn(2, BS, C, device="meta"))
    except RuntimeError as e:
        if "device" in str(e):
            raise AssertionError(f"{name}: 换设备后报错，遮罩（以及 RoPE 的 cos/sin）应该用 register_buffer 注册") from None
        raise


def check_grad(m, name):
    m.train()
    m(torch.randn(2, BS, C)).pow(2).mean().backward()
    missing = [n for n, p in m.named_parameters() if p.grad is None]
    assert not missing, f"{name}: 这些参数没有梯度：{missing}"
    m.zero_grad()
    m.eval()


def check_rope():
    hs, base = 8, 10000
    cos, sin = model.precompute_rope(hs, BS)
    assert cos.shape[0] == BS and sin.shape[0] == BS, f"cos/sin 的第 0 维应该是位置，长度 {BS}，实际 {cos.shape[0]}"

    expected = torch.cos(base ** (-torch.arange(0, hs, 2).float() / hs))
    got = cos[1].flatten().float()
    ok = all((got - e).abs().min() < 1e-4 for e in expected) and all((expected - g).abs().min() < 1e-4 for g in got)
    assert ok, f"位置 1 的 cos 值应该是 cos(θ_i)，θ_i = base^(-2i/d)，即 {expected.numpy().round(4)}；实际 {got.numpy().round(4)}"
    cos2, _ = model.precompute_rope(hs, BS, base=100)
    assert not torch.allclose(cos2, cos), "改了 base，cos 没变：base 参数没用上"

    x = torch.randn(2, H, BS, hs)
    y = model.apply_rope(x, cos, sin)
    assert y.shape == x.shape, f"apply_rope 输出形状 {tuple(y.shape)}，应该和输入一样 {tuple(x.shape)}"
    assert torch.allclose(y[:, :, 0], x[:, :, 0], atol=1e-5), "位置 0 的旋转角度是 0，向量应该不变"
    assert not torch.allclose(y[:, :, 1], x[:, :, 1], atol=1e-3), "位置 1 的向量没有变化，没转起来"
    assert torch.allclose(y.norm(dim=-1), x.norm(dim=-1), atol=1e-4), "旋转不应该改变向量的长度，检查配对和正负号"
    assert torch.allclose(model.apply_rope(x[:, :, :7], cos[:7], sin[:7]), y[:, :, :7], atol=1e-5), \
        "T=7 时结果和长序列的前 7 个位置不一致"

    # 同一个 q、k 放在每个位置上，分数 S[m, n] 应该只和 m - n 有关
    q, k = torch.randn(hs), torch.randn(hs)
    rq = model.apply_rope(q.expand(1, 1, BS, hs), cos, sin)[0, 0]
    rk = model.apply_rope(k.expand(1, 1, BS, hs), cos, sin)[0, 0]
    S = rq @ rk.T
    assert torch.allclose(S[1:, 1:], S[:-1, :-1], atol=1e-4), \
        "q·k 不只和相对位置 m-n 有关：同一对 q、k 整体平移后分数变了，检查旋转公式和配对方式是否一致"


def check_attn_uses_rope(attn):
    """没有位置信息时，打乱前面 token 的顺序，最后一个位置的输出不变；用上 RoPE 以后应该变。"""
    torch.manual_seed(1)
    x = torch.randn(1, BS, C)
    xp = x.clone()
    xp[:, :-1] = x[:, torch.randperm(BS - 1)]
    assert not torch.allclose(attn(x)[:, -1], attn(xp)[:, -1], atol=1e-5), \
        "注意力对前面 token 的顺序不敏感：RoPE 还没接进 CausalSelfAttention"


def main():
    missing = [n for n in ("CausalSelfAttention", "FeedForward", "Block") if not hasattr(model, n)]
    if missing:
        print(f"还没写：{', '.join(missing)}，先只测已经写好的部分")

    torch.manual_seed(0)
    mods = {}
    if hasattr(model, "CausalSelfAttention"):
        mods["注意力"] = model.CausalSelfAttention(C, H, BS, 0.0).eval()
    if hasattr(model, "FeedForward"):
        mods["FFN"] = model.FeedForward(C, 0.0).eval()
    if hasattr(model, "Block"):
        mods["Block"] = model.Block(C, H, BS, 0.0).eval()

    for name, m in mods.items():
        check_shape(m, name)
        check_grad(m, name)
    for name in ("注意力", "Block"):
        if name in mods:
            check_causal(mods[name], name)
            check_batch_independent(mods[name], name)
    has_rope = hasattr(model, "precompute_rope") and hasattr(model, "apply_rope")
    if has_rope:
        check_rope()
        if "注意力" in mods:
            check_attn_uses_rope(mods["注意力"])
    if "注意力" in mods:
        check_device(model.CausalSelfAttention, (C, H, BS, 0.0), "注意力")
        assert any(isinstance(x, nn.Dropout) for x in mods["注意力"].modules()), "注意力里还缺 Dropout"
    if "Block" in mods:
        assert sum("Norm" in type(x).__name__ for x in mods["Block"].modules()) == 2, "Block 里应该有两个归一化层（LayerNorm 或 RMSNorm）"
        x = torch.randn(4, BS, C) * 3 + 0.5
        for norm in (x_ for x_ in mods["Block"].modules() if "Norm" in type(x_).__name__):
            rms = norm(x).pow(2).mean(-1).sqrt()
            assert torch.allclose(rms, torch.ones_like(rms), atol=1e-2), \
                f"{type(norm).__name__} 的输出 RMS 不是 1（实际约 {rms.mean().item():.2f}），归一化公式有问题"
        m = model.Block(C, H, BS, 0.5).train()
        x = torch.randn(2, BS, C)
        assert not torch.allclose(m(x), m(x)), "train 模式下两次输出一样，Dropout 没生效"

    print(("全部通过 ✓" if not missing else "已写的部分通过 ✓") + ("（含 RoPE）" if has_rope else "（RoPE 还没写）"))
    print("参数量：" + "，".join(f"{n} {n_params(m)}" for n, m in mods.items()) + f"（C={C}）")
    if not missing:
        print("自己算一下这三个数是怎么来的，写进笔记。")


if __name__ == "__main__":
    main()
