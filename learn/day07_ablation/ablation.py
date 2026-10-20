"""Day 7 消融实验：RMSNorm、RoPE、SwiGLU 各自贡献了多少？

从 GPT 基线出发，每次只换一个组件，再和三个都换的 LLaMA 风格对比；
最后加上 Day 6 手写的 Block，看它是否和 Day 5 的 LLaMA 风格训练得一样好。

| 配置       | 归一化    | 位置编码             | FFN                    |
|------------|-----------|----------------------|------------------------|
| 基线       | LayerNorm | 可学习的绝对位置编码 | ReLU，4 倍             |
| +RMSNorm   | RMSNorm   | 同基线               | 同基线                 |
| +RoPE      | 同基线    | RoPE                 | 同基线                 |
| +SwiGLU    | 同基线    | 同基线               | SwiGLU，约 8/3 倍      |
| LLaMA 风格 | RMSNorm   | RoPE                 | SwiGLU                 |
| Day 6 手写 | RMSNorm   | RoPE                 | SwiGLU（learn/day06_scratch/model.py） |

控制变量：
- 前五个配置共用同一种批量注意力实现（不带 bias），只有表里的三列不同。
  所以「基线」和 Day 4 的 GPT 略有差别：注意力写法不同，lm_head 不带 bias。
- 数据、超参数、训练步数都沿用 Day 4。
- 每个种子先初始化模型，再重新设定随机种子去取 batch，
  这样同一个种子下，所有配置看到的训练数据完全一样。
- 每个配置跑 3 个种子，报告平均值和标准差：单次的差异可能只是随机波动。

运行（MPS 上大约 30 分钟）：
    .venv/bin/python learn/day07_ablation/ablation.py
"""

import importlib.util
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "day04_gpt"))
sys.path.insert(0, str(ROOT / "day05_llama"))
import gpt as day4  # noqa: E402
from components import RMSNorm, SwiGLU, apply_rope, precompute_rope  # noqa: E402

# Day 6 的文件也叫 model.py，按路径单独加载，避免和其他模块重名
_spec = importlib.util.spec_from_file_location("day6_model", ROOT / "day06_scratch" / "model.py")
day6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(day6)

SEEDS = [1337, 1, 2]


class Attention(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout, rope):
        super().__init__()
        self.n_head, self.head_dim, self.dropout, self.rope = n_head, n_embd // n_head, dropout, rope
        self.qkv_proj = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.o_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.resid_dropout = nn.Dropout(dropout)
        if rope:
            cos, sin = precompute_rope(self.head_dim, block_size)
            self.register_buffer("cos", cos, persistent=False)
            self.register_buffer("sin", sin, persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = (t.view(B, T, self.n_head, self.head_dim).transpose(1, 2) for t in self.qkv_proj(x).split(C, dim=-1))
        if self.rope:
            q, k = apply_rope(q, self.cos[:T], self.sin[:T]), apply_rope(k, self.cos[:T], self.sin[:T])
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        return self.resid_dropout(self.o_proj(out.transpose(1, 2).reshape(B, T, C)))


class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout, rms, rope, swiglu):
        super().__init__()
        norm = RMSNorm if rms else nn.LayerNorm
        self.norm1, self.norm2 = norm(n_embd), norm(n_embd)
        self.attn = Attention(n_embd, n_head, block_size, dropout, rope)
        # SwiGLU 的中间维度和 Day 5 一样取 8/3 倍并对齐到 32 的倍数，参数量和 4 倍 ReLU FFN 接近
        self.ffn = SwiGLU(n_embd, 32 * round(8 * n_embd / 3 / 32), dropout) if swiglu else day4.FeedForward(n_embd, dropout)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class LM(nn.Module):
    """token embedding →（位置 embedding）→ N 个 Block → 最后的归一化 → lm_head。"""

    def __init__(self, blocks, final_norm, pos_embedding):
        super().__init__()
        self.token_embedding = nn.Embedding(day4.VOCAB_SIZE, day4.N_EMBD)
        self.position_embedding = nn.Embedding(day4.BLOCK_SIZE, day4.N_EMBD) if pos_embedding else None
        self.blocks = nn.Sequential(*blocks)
        self.norm = final_norm
        self.lm_head = nn.Linear(day4.N_EMBD, day4.VOCAB_SIZE, bias=False)
        self.apply(lambda m: day4.GPT._init_weights(self, m))

    def forward(self, idx, targets=None):
        x = self.token_embedding(idx)
        if self.position_embedding is not None:
            x = x + self.position_embedding(torch.arange(idx.shape[1], device=idx.device))
        logits = self.lm_head(self.norm(self.blocks(x)))
        loss = None if targets is None else F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss


def configurable(rms=False, rope=False, swiglu=False):
    args = (day4.N_EMBD, day4.N_HEAD, day4.BLOCK_SIZE, day4.DROPOUT)
    blocks = [Block(*args, rms=rms, rope=rope, swiglu=swiglu) for _ in range(day4.N_LAYER)]
    final_norm = RMSNorm(day4.N_EMBD) if rms else nn.LayerNorm(day4.N_EMBD)
    return LM(blocks, final_norm, pos_embedding=not rope)


def handwritten_day6():
    args = (day4.N_EMBD, day4.N_HEAD, day4.BLOCK_SIZE, day4.DROPOUT)
    return LM([day6.Block(*args) for _ in range(day4.N_LAYER)], day6.RMSNorm(day4.N_EMBD), pos_embedding=False)


CONFIGS = {
    "基线": lambda: configurable(),
    "+RMSNorm": lambda: configurable(rms=True),
    "+RoPE": lambda: configurable(rope=True),
    "+SwiGLU": lambda: configurable(swiglu=True),
    "LLaMA 风格": lambda: configurable(rms=True, rope=True, swiglu=True),
    "Day 6 手写": handwritten_day6,
}


def run(build, seed, splits):
    torch.manual_seed(seed)
    model = build().to(day4.DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=day4.LR)
    torch.manual_seed(seed + 10_000)  # 取 batch 的随机序列只由种子决定，和模型结构无关
    history = {}
    for step in range(day4.MAX_STEPS + 1):
        if step % day4.EVAL_INTERVAL == 0:
            history[step] = day4.estimate_loss(model, splits)["val"]
        if step == day4.MAX_STEPS:
            break
        x, y = day4.get_batch(splits["train"], day4.BATCH_SIZE, day4.BLOCK_SIZE)
        _, loss = model(x.to(day4.DEVICE), y.to(day4.DEVICE))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return sum(p.numel() for p in model.parameters()), history


def main():
    data = torch.tensor(day4.encode(day4.text), dtype=torch.long)
    n = int(0.9 * len(data))
    splits = {"train": data[:n], "val": data[n:]}
    print(f"device={day4.DEVICE}，{day4.MAX_STEPS} 步，种子 {SEEDS}", flush=True)

    results, t0 = {}, time.time()
    for name, build in CONFIGS.items():
        for seed in SEEDS:
            n_params, history = run(build, seed, splits)
            results.setdefault(name, {"params": n_params, "runs": []})["runs"].append(history)
            print(f"{name:<10} seed {seed:>4}：val {history[day4.MAX_STEPS]:.4f}  （累计 {time.time() - t0:.0f}s）", flush=True)

    base = statistics.mean(r[day4.MAX_STEPS] for r in results["基线"]["runs"])
    print(f"\n== 第 {day4.MAX_STEPS} 步验证集 loss（{len(SEEDS)} 个种子） ==")
    print(f"{'配置':<10} {'参数量':>9} {'平均':>8} {'标准差':>7} {'比基线':>8}   第 500 步")
    for name, r in results.items():
        finals = [h[day4.MAX_STEPS] for h in r["runs"]]
        early = statistics.mean(h[500] for h in r["runs"])
        mean, std = statistics.mean(finals), statistics.stdev(finals)
        print(f"{name:<10} {r['params']:>9,} {mean:>8.4f} {std:>7.4f} {mean - base:>+8.4f}   {early:.4f}")


if __name__ == "__main__":
    main()
