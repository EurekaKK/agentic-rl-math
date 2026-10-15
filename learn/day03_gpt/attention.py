"""Day 3：self-attention 背后的数学技巧。

把每个 raise NotImplementedError 换成你的实现，然后运行本文件自动检查：
    .venv/bin/python learn/day03_gpt/attention.py

前三个练习做的是同一件事：「前缀平均」，即 out[b, t] = x[b, 0..t] 的平均值。
每个位置只能看到自己和之前的位置，看不到未来，这就是 GPT 的因果性。
"""

import inspect

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------
# 练习 4：用循环求前缀平均（最直接，但慢）
# ----------------------------------------------------------------------


def prefix_mean_loop(x: torch.Tensor):
    """x: (B, T, C) → 返回 (B, T, C)，out[b, t] = x[b, :t+1] 在时间维上的平均。"""
    B, T, C = x.shape
    ans = torch.zeros_like(x)
    for t in range(T):
        xprev = x[:, :t+1] # (B, t+1, C)
        ans[:, t] = xprev.mean(dim=1)
    return ans

# ----------------------------------------------------------------------
# 练习 5：用矩阵乘法求前缀平均（不许用 for 循环）
# ----------------------------------------------------------------------


def prefix_mean_matmul(x: torch.Tensor):
    """构造一个 (T, T) 的权重矩阵 wei，让 wei @ x 恰好等于前缀平均。

    - wei 的第 t 行应该长什么样？（提示：torch.tril 取下三角）
    - (T, T) @ (B, T, C) 的结果是什么形状？用 Day 2 的广播规则推一下
    """
    B, T, C = x.shape
    w = torch.tril(torch.ones(T, T, device=x.device)) # (T, T)
    w = w / torch.sum(w, dim=1, keepdim=True)
    return w @ x

# ----------------------------------------------------------------------
# 练习 6：用 softmax + 遮罩求前缀平均（不许用 for 循环）
# ----------------------------------------------------------------------


def prefix_mean_softmax(x):
    """从全 0 的 (T, T) 矩阵出发：把「未来」的位置填成 -inf，再按行做 softmax，得到的就是练习 5 的 wei。

    - 用 masked_fill 填 -inf
    - 为什么填 -inf 能让未来位置的权重变成 0？
    - 这个写法的好处：全 0 换成「数据算出来的分数」，就是 self-attention
    """
    B, T, C = x.shape
    w = torch.zeros(T, T, device=x.device)
    w = w.masked_fill(torch.tril(torch.ones(T, T, device=x.device) == 0, float("-inf"))
    w = F.softmax(w, dim=-1)
    return w @ x


# ----------------------------------------------------------------------
# 练习 7：单头因果 self-attention
# ----------------------------------------------------------------------


class Head(nn.Module):
    def __init__(self, n_embd, head_size):
        super().__init__()
        # key、query、value 三个线性层，n_embd → head_size，都不带 bias
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

    def forward(self, x):
        """x: (B, T, n_embd) → 返回 (B, T, head_size)

        1. 算出 q、k、v，形状都是 (B, T, head_size)
        2. 注意力分数 = q 和 k 的转置相乘，再乘以 head_size ** -0.5，形状 (B, T, T)
           （k 只转置最后两维，用 k.transpose(-2, -1)）
        3. 遮住未来，按最后一维 softmax，得到权重 (B, T, T)
        4. 权重乘 v，得到输出

        不许用 F.scaled_dot_product_attention，请手写。
        """
        q, k, v = self.query(x), self.key(x), self.value(x)
        _, T, head_size = q.shape
        w = q @ k.transpose(-2, -1) * head_size ** -0.5
        w = w.masked_fill(torch.tril(torch.ones(T, T, device=x.device)) == 0, float("-inf"))
        w = F.softmax(w, dim=-1)
        return w @ v


# ======================================================================
# 检查代码，不用改
# ======================================================================


def _body(fn):
    """取函数体的源码（去掉 def 那一行和 docstring）。"""
    return inspect.getsource(fn).split("\n", 1)[1].split('"""')[-1]


def _ref_prefix_mean(x):
    # 另一种写法：累加和除以个数
    T = x.shape[1]
    return x.cumsum(dim=1) / torch.arange(1, T + 1, dtype=x.dtype).view(1, T, 1)


def _check_device(run):
    """在 meta 设备上运行一遍：只算形状、不占内存，但和 GPU 一样会检查设备是否一致。"""
    try:
        run()
    except RuntimeError as e:
        if "device" in str(e):
            raise AssertionError(
                "数值都对，但输入不在 CPU 上时会报设备不一致：函数里新建的张量要用 device=x.device"
            ) from None
        raise


def _check_prefix(fn, no_loop):
    if no_loop:
        assert "for " not in _body(fn), "这个练习不许用 for 循环"
    x = torch.randn(4, 8, 2)
    out = fn(x)
    assert out.shape == (4, 8, 2), f"输出形状 {tuple(out.shape)}，应该是 (4, 8, 2)"
    assert torch.allclose(out, _ref_prefix_mean(x), atol=1e-5), "结果不等于前缀平均"
    out = fn(torch.randn(2, 5, 3))
    assert out.shape == (2, 5, 3), "换一个 T 就不对了，T 是不是写死了？"
    _check_device(lambda: fn(torch.randn(2, 5, 3, device="meta")))


def _check_head():
    assert "scaled_dot_product_attention" not in _body(Head.forward), "不许用 F.scaled_dot_product_attention"
    torch.manual_seed(0)
    head = Head(32, 16)
    for name in ("key", "query", "value"):
        layer = getattr(head, name, None)
        assert isinstance(layer, nn.Linear), f"需要一个叫 {name} 的 nn.Linear"
        assert layer.bias is None, f"{name} 不应该带 bias"
        assert layer.weight.shape == (16, 32), f"{name} 的权重形状应该是 (16, 32)"

    x = torch.randn(4, 8, 32)
    out = head(x)
    assert out.shape == (4, 8, 16), f"输出形状 {tuple(out.shape)}，应该是 (4, 8, 16)"

    # 因果性：改动第 5 个位置之后的输入，前 5 个位置的输出不应该变
    x2 = x.clone()
    x2[:, 5:] = torch.randn(4, 3, 32)
    assert torch.allclose(head(x2)[:, :5], out[:, :5], atol=1e-5), "改了未来的输入，过去的输出变了：遮罩不对"

    # 第 0 个位置只能看到自己，输出应该等于它自己的 value
    assert torch.allclose(out[:, 0], head.value(x[:, 0]), atol=1e-5), "第 0 个位置的输出应该等于它自己的 v"

    _check_device(lambda: Head(32, 16).to("meta")(torch.randn(4, 8, 32, device="meta")))

    # 和 PyTorch 的标准实现对比（会检查到缩放因子）
    with torch.no_grad():
        ref = F.scaled_dot_product_attention(head.query(x), head.key(x), head.value(x), is_causal=True)
    assert torch.allclose(out, ref, atol=1e-5), "因果性没问题，但数值和标准注意力不一致：检查缩放因子和 softmax 的维度"


CHECKS = [
    ("练习 4  循环求前缀平均", lambda: _check_prefix(prefix_mean_loop, no_loop=False)),
    ("练习 5  矩阵乘法求前缀平均", lambda: _check_prefix(prefix_mean_matmul, no_loop=True)),
    ("练习 6  softmax + 遮罩求前缀平均", lambda: _check_prefix(prefix_mean_softmax, no_loop=True)),
    ("练习 7  单头因果 self-attention", _check_head),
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
