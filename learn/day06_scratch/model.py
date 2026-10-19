"""Day 6：不看任何资料，从零手写 CausalSelfAttention、FeedForward、Block。

接口要求见 check.py 开头。写完运行：.venv/bin/python learn/day06_scratch/check.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

"""
在同目录的 model.py 里从零写出下面三个类（构造参数按这个顺序）：

    CausalSelfAttention(n_embd, n_head, block_size, dropout)   # 批量写法，不要用 Day 4 的 Head 列表
    FeedForward(n_embd, dropout)
    Block(n_embd, n_head, block_size, dropout)                 # Pre-LN + 残差

forward(x) 输入 (B, T, C)，输出 (B, T, C)，T 可以小于 block_size。
"""

class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout) -> None:
        super().__init__()
        self.transform = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.n_head = n_head
        self.attn_dropout = nn.Dropout(dropout)
        self.out_dropout = nn.Dropout(dropout)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.proj = nn.Linear(n_embd, n_embd, bias=False)

        cos, sin = precompute_rope(n_embd // n_head, block_size)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, x):
        q, k, v = torch.chunk(self.transform(x), 3, dim=-1)
        B, T, C = q.shape
        q = torch.permute(q.view(B, T, self.n_head, C // self.n_head), (0, 2, 1, 3))
        k = torch.permute(k.view(B, T, self.n_head, C // self.n_head), (0, 2, 1, 3))
        v = torch.permute(v.view(B, T, self.n_head, C // self.n_head), (0, 2, 1, 3))
        q = apply_rope(q, self.cos[:T, :], self.sin[:T, :])
        k = apply_rope(k, self.cos[:T, :], self.sin[:T, :])
        w = q @ k.transpose(-2, -1) * (C // self.n_head) ** -0.5
        attn = self.attn_dropout(torch.softmax(w.masked_fill(self.tril[:T, :T] == 0, float("-inf")), dim = -1))
        out = attn @ v # (B, n_head, T, C//n_head)
        out = out.permute(0, 2, 1, 3).reshape(B, T, -1)
        out = self.proj(out)
        return self.out_dropout(out)
    
class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout) -> None:
        super().__init__()
        self.up = nn.Linear(n_embd, 8 * n_embd // 3, bias=False)
        self.down = nn.Linear(8 * n_embd // 3, n_embd, bias=False)
        self.gate = nn.Linear(n_embd, 8 * n_embd // 3, bias=False)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        return self.dropout(self.down(self.up(x) * F.silu(self.gate(x))))
    
class RMSNorm(nn.Module):
    def __init__(self, n_embd, eps = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones((n_embd,)))

    def forward(self, x: torch.Tensor):
        x = x * torch.rsqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return x * self.weight
    
class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout) -> None:
        super().__init__()
        self.ca = CausalSelfAttention(n_embd, n_head, block_size, dropout)
        self.ffn = FeedForward(n_embd, dropout)
        self.n1 = RMSNorm(n_embd)
        self.n2 = RMSNorm(n_embd)

    def forward(self, x):
        x = x + self.ca(self.n1(x))
        x = x + self.ffn(self.n2(x))
        return x

"""
加做 RoPE：再写两个函数，然后在 CausalSelfAttention 里接上（只作用在 q、k 上）：

    precompute_rope(head_size, max_len, base=10000) -> (cos, sin)   # 第 0 维是位置，形状自己定
    apply_rope(x, cos, sin) -> 和 x 同形状                           # x: (B, n_head, T, head_size)，cos/sin 已截成前 T 个位置

写了这两个函数，检查器就会测 RoPE 本身，并要求注意力用上它。
"""

def precompute_rope(head_size, max_len, base=10000):
    i_2 = torch.arange(0, head_size, 2)
    theta_i = base ** (-i_2 / head_size)
    m = torch.arange(max_len)
    angle = torch.outer(m, theta_i)
    angle = torch.cat([angle, angle], dim=-1)
    return torch.cos(angle), torch.sin(angle)

def apply_rope(x, cos, sin):
    x1, x2 = torch.chunk(x, 2, dim=-1)
    rotate = torch.cat([-x2, x1], dim=-1)
    return x * cos + rotate * sin
