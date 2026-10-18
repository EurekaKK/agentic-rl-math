"""Day 5 对比实验：Day 4 的 GPT vs 换上 RMSNorm、RoPE、SwiGLU 的 LLaMA 风格模型。

两个模型用同样的数据、超参数、随机种子和训练步数，只有结构不同：

| 组件     | Day 4 GPT                  | LLaMA 风格                  |
|----------|----------------------------|-----------------------------|
| 位置编码 | 可学习的绝对位置 embedding | RoPE，旋转 q 和 k            |
| 归一化   | LayerNorm                  | RMSNorm                     |
| FFN      | ReLU，中间维度 4 倍        | SwiGLU，中间维度约 8/3 倍    |
| 线性层   | 部分带 bias                | 全部不带 bias               |

运行（先确保 components.py 的检查全部通过）：
    .venv/bin/python learn/day05_llama/compare.py
"""

import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent / "day04_gpt"))
import gpt as day4  # noqa: E402  Day 4 你写的 GPT、数据和超参数
from components import RMSNorm, SwiGLU, apply_rope, precompute_rope  # noqa: E402


class LlamaAttention(nn.Module):
    """多头因果注意力的批量写法（所有头一次算完），在 q、k 上加 RoPE。"""

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.n_head, self.head_dim, self.dropout = n_head, n_embd // n_head, dropout
        self.qkv_proj = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.o_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.resid_dropout = nn.Dropout(dropout)
        cos, sin = precompute_rope(self.head_dim, block_size)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv_proj(x).split(C, dim=-1)  # 各 (B, T, C)
        q, k, v = (t.view(B, T, self.n_head, self.head_dim).transpose(1, 2) for t in (q, k, v))  # (B, H, T, hd)
        q = apply_rope(q, self.cos[:T], self.sin[:T])  # 位置信息只加在 q、k 上，v 不旋转
        k = apply_rope(k, self.cos[:T], self.sin[:T])
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )  # (B, H, T, hd)
        out = out.transpose(1, 2).reshape(B, T, C)  # 等价于把各头拼接起来
        return self.resid_dropout(self.o_proj(out))


class LlamaBlock(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        # 让 SwiGLU 的参数量和 4 倍 ReLU FFN 差不多：3 × C × h ≈ 2 × C × 4C，h ≈ 8C/3，再取整到 32 的倍数
        hidden = 32 * round(8 * n_embd / 3 / 32)
        self.attn_norm = RMSNorm(n_embd)
        self.attn = LlamaAttention(n_embd, n_head, block_size, dropout)
        self.ffn_norm = RMSNorm(n_embd)
        self.ffn = SwiGLU(n_embd, hidden, dropout)

    def forward(self, x):
        x = x + self.attn(self.attn_norm(x))
        return x + self.ffn(self.ffn_norm(x))


class LlamaGPT(nn.Module):
    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size, dropout):
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, n_embd)  # 没有位置 embedding
        self.blocks = nn.Sequential(*[LlamaBlock(n_embd, n_head, block_size, dropout) for _ in range(n_layer)])
        self.norm = RMSNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.apply(lambda m: day4.GPT._init_weights(self, m))  # 复用 Day 4 的初始化

    def forward(self, idx, targets=None):
        logits = self.lm_head(self.norm(self.blocks(self.token_embedding(idx))))
        loss = None if targets is None else F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.block_size :])
            idx = torch.cat([idx, torch.multinomial(F.softmax(logits[:, -1], dim=-1), 1)], dim=1)
        return idx


def run(name, model_cls, splits):
    torch.manual_seed(1337)
    args = (day4.VOCAB_SIZE, day4.N_EMBD, day4.N_HEAD, day4.N_LAYER, day4.BLOCK_SIZE, day4.DROPOUT)
    model = model_cls(*args).to(day4.DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=day4.LR)
    print(f"\n== {name}：参数量 {n_params:,} ==")
    history, t0 = {}, time.time()
    for step in range(day4.MAX_STEPS + 1):
        if step % day4.EVAL_INTERVAL == 0:
            losses = day4.estimate_loss(model, splits)
            history[step] = losses["val"]
            print(f"step {step:>5}: train {losses['train']:.4f}  val {losses['val']:.4f}  ({time.time() - t0:.0f}s)")
        if step == day4.MAX_STEPS:
            break
        x, y = day4.get_batch(splits["train"], day4.BATCH_SIZE, day4.BLOCK_SIZE)
        _, loss = model(x.to(day4.DEVICE), y.to(day4.DEVICE))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.eval()
    start = torch.zeros((1, 1), dtype=torch.long, device=day4.DEVICE)
    sample = day4.decode(model.generate(start, 300)[0].tolist())
    return n_params, history, time.time() - t0, sample


def main():
    data = torch.tensor(day4.encode(day4.text), dtype=torch.long)
    n = int(0.9 * len(data))
    splits = {"train": data[:n], "val": data[n:]}

    results = {name: run(name, cls, splits) for name, cls in [("Day 4 GPT", day4.GPT), ("LLaMA 风格", LlamaGPT)]}

    print("\n== 验证集 loss 对比 ==")
    names = list(results)
    print(f"{'step':>6}  " + "  ".join(f"{n:>12}" for n in names))
    for step in results[names[0]][1]:
        print(f"{step:>6}  " + "  ".join(f"{results[n][1][step]:>12.4f}" for n in names))
    print(f"{'参数量':>5}  " + "  ".join(f"{results[n][0]:>12,}" for n in names))
    print(f"{'耗时':>6}  " + "  ".join(f"{results[n][2]:>11.0f}s" for n in names))
    for name in names:
        print(f"\n== {name} 生成的文本 ==\n{results[name][3]}")


if __name__ == "__main__":
    main()
