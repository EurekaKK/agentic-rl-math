"""10 分钟动手：亲眼看到 mask=0 的 token「不产生 loss，但仍在上下文里」。

序列长度 4，mask = [1, 0, 1, 1]：第 1 个位置是「工具返回」，其余是模型生成。
同一个初始权重跑两遍（全 1 mask / 带 0 mask），对比梯度：

1. ``logits.grad[1]``：带 0 的版本里恰好是 0 —— 这个位置自己的预测项被排除了；
2. ``embedding.grad[1]``：两个版本都非 0 —— 后面的 token 通过 causal attention
   看到了它，梯度从后面传了回来。

这两条合起来就是正确的说法：**掩掉的是「预测这些 token」这一项，不是把它们从计算图里摘掉**。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

torch.manual_seed(0)

SEQ_LEN = 4
DIM = 8
VOCAB = 6
MASK = torch.tensor([1, 0, 1, 1])


def build():
    return (
        torch.randn(VOCAB, DIM, requires_grad=True),  # token embedding
        torch.randn(DIM, DIM, requires_grad=True),  # W_qkv
        torch.randn(DIM, VOCAB, requires_grad=True),  # W_out
    )


def forward(embedding, w_qkv, w_out, token_ids):
    x = embedding[token_ids]  # (T, D)
    qkv = x @ w_qkv  # 单头，q=k=v
    scores = qkv @ qkv.T / DIM**0.5
    causal = torch.tril(torch.ones(SEQ_LEN, SEQ_LEN, dtype=torch.bool))
    attn = torch.softmax(scores.masked_fill(~causal, float("-inf")), dim=-1)
    h = attn @ qkv + x  # 残差：让梯度也能直接回流
    return h @ w_out  # (T, V)


def run(mask: torch.Tensor):
    embedding, w_qkv, w_out = build()
    token_ids = torch.arange(SEQ_LEN)
    targets = torch.tensor([1, 2, 3, 4])

    logits = forward(embedding, w_qkv, w_out, token_ids)
    logits.retain_grad()
    per_token = F.cross_entropy(logits, targets, reduction="none")
    loss = (per_token * mask).sum() / mask.sum()
    loss.backward()
    return {
        "loss": loss.item(),
        "logits_grad_norm": logits.grad.norm(dim=-1),  # 每个位置的预测项有没有贡献
        "embedding_grad_norm": embedding.grad.norm(dim=-1),  # 位置本身有没有收到梯度
    }


unmasked = run(torch.ones(SEQ_LEN))
masked = run(MASK)

print(f"logits 梯度范数（按位置）")
print(f"  mask 全 1 : {unmasked['logits_grad_norm'].tolist()}")
print(f"  mask=0@1  : {masked['logits_grad_norm'].tolist()}")
print(f"embedding 梯度范数（按位置）")
print(f"  mask 全 1 : {unmasked['embedding_grad_norm'].tolist()}")
print(f"  mask=0@1  : {masked['embedding_grad_norm'].tolist()}")

# 1) 该位置的预测项被排除：logits 梯度恰好为 0
assert masked["logits_grad_norm"][1].item() == 0.0
assert unmasked["logits_grad_norm"][1].item() > 0.0

# 2) 但它还在上下文里：embedding 的梯度仍然非 0（从后面的 token 传回来）
assert masked["embedding_grad_norm"][1].item() > 0.0

# 3) 其他位置的梯度照常
assert masked["logits_grad_norm"][0].item() > 0.0
assert masked["logits_grad_norm"][2].item() > 0.0

print("\nok: mask=0 的位置不产生自己的 loss 项，但仍通过 attention 参与后面的计算")
print("注：embedding[1] 的梯度很小是后续位置的 attention 权重被摊薄，关键是它不为 0；")
print("    把 MASK 改成全 1 再跑，logits 梯度在位置 1 会从 0 变成非 0 —— 那就是「工具 token 进了 loss」。")
