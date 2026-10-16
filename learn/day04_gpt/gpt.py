"""Day 4：从零搭一个字符级 GPT。

先运行检查，全部通过后再训练：
    .venv/bin/python learn/day04_gpt/gpt.py --check
    .venv/bin/python learn/day04_gpt/gpt.py

模型结构（从下往上）：
    字符编号 → token embedding + position embedding
             → N 个 Block（每个 Block：LayerNorm → 多头注意力 → 残差，LayerNorm → FFN → 残差）
             → 最后一个 LayerNorm → lm_head（线性层）→ 每个位置对下一个字符的 logits
"""

import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------
# 超参数（Mac 上几分钟能训完的小配置；视频里的完整配置见文件末尾的说明）
# ----------------------------------------------------------------------
BATCH_SIZE = 32
BLOCK_SIZE = 64  # 上下文长度
N_EMBD = 128  # 每个 token 的向量维度
N_HEAD = 4  # 注意力头数，每个头的维度 = N_EMBD // N_HEAD
N_LAYER = 4  # Block 的个数
DROPOUT = 0.1
MAX_STEPS = 3000
LR = 1e-3
EVAL_INTERVAL = 500
EVAL_ITERS = 100
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

# ----------------------------------------------------------------------
# 数据（已写好，和 Day 3 一样）
# ----------------------------------------------------------------------
DATA_PATH = Path(__file__).parent.parent / "day03_gpt" / "data" / "input.txt"
text = DATA_PATH.read_text(encoding="utf-8")
chars = sorted(set(text))
VOCAB_SIZE = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}


def encode(s):
    return [stoi[ch] for ch in s]


def decode(ids):
    return "".join(itos[i] for i in ids)


def get_batch(data, batch_size, block_size):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])
    return x, y


# ----------------------------------------------------------------------
# 练习 1：单个注意力头（在 Day 3 的基础上加两处）
# ----------------------------------------------------------------------


class Head(nn.Module):
    def __init__(self, n_embd, head_size, block_size, dropout):
        super().__init__()
        # - key、query、value 三个线性层，和 Day 3 一样（属性名用 key、query、value）
        # - 用 self.register_buffer("tril", ...) 预先存一个 (block_size, block_size) 的下三角矩阵
        #   buffer 会跟着 model.to(device) 移动，但不是参数，不会被优化器更新
        # - 一个 nn.Dropout(dropout)，作用在 softmax 之后的注意力权重上
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.do = nn.Dropout(dropout)

    def forward(self, x):
        """x: (B, T, n_embd) → (B, T, head_size)。遮罩用 self.tril[:T, :T]。"""
        q, k, v = self.query(x), self.key(x), self.value(x)
        B, T, head_size = q.shape
        w = q @ k.transpose(-2, -1) * head_size ** -0.5
        w = torch.softmax(w.masked_fill(self.tril[:T, :T] == 0, float("-inf")), dim=-1)
        w = self.do(w)
        return w @ v


# ----------------------------------------------------------------------
# 练习 2：多头注意力
# ----------------------------------------------------------------------


class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        # - n_head 个 Head，每个 head_size = n_embd // n_head，放进 nn.ModuleList
        #   （为什么不能用普通 Python 列表？想想 model.parameters() 怎么找到它们）
        # - 一个输出投影 self.proj = nn.Linear(n_embd, n_embd)
        # - 一个 nn.Dropout(dropout)，作用在投影之后
        self.heads = nn.ModuleList([Head(n_embd, n_embd // n_head, block_size, dropout) for _ in range(n_head)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.do = nn.Dropout(dropout)

    def forward(self, x):
        """x: (B, T, n_embd) → (B, T, n_embd)

        每个头输出 (B, T, head_size)，在最后一维拼接（torch.cat）回 (B, T, n_embd)，再投影、dropout。
        """
        out = [h(x) for h in self.heads]
        out = torch.cat(out, dim=-1)
        out = self.proj(out)
        return self.do(out)


# ----------------------------------------------------------------------
# 练习 3：前馈网络（FFN）
# ----------------------------------------------------------------------


class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()
        # 用 nn.Sequential 依次放：
        # Linear(n_embd → 4 * n_embd) → ReLU → Linear(4 * n_embd → n_embd) → Dropout
        self.ffn = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        """x: (B, T, n_embd) → (B, T, n_embd)。注意：每个位置独立计算，位置之间不交换信息。"""
        return self.ffn(x)


# ----------------------------------------------------------------------
# 练习 4：Transformer Block（Pre-LN + 残差）
# ----------------------------------------------------------------------


class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        # 属性名用 sa（多头注意力）、ffwd（前馈网络）、ln1、ln2（两个 nn.LayerNorm(n_embd)）
        self.sa = MultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.ffwd = FeedForward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2=  nn.LayerNorm(n_embd)

    def forward(self, x):
        """x: (B, T, n_embd) → (B, T, n_embd)

        Pre-LN 的写法：先 LayerNorm，再进子层，最后加回原来的 x（残差连接）。
            x = x + 注意力(ln1(x))
            x = x + FFN(ln2(x))
        """
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

# ----------------------------------------------------------------------
# 练习 5：完整的 GPT
# ----------------------------------------------------------------------


class GPT(nn.Module):
    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size, dropout):
        super().__init__()
        self.block_size = block_size
        # - token_embedding：nn.Embedding(vocab_size, n_embd)，每个字符一个向量
        # - position_embedding：nn.Embedding(block_size, n_embd)，每个位置一个向量
        # - n_layer 个 Block，用 nn.Sequential 串起来
        # - 最后的 nn.LayerNorm(n_embd)，和 lm_head = nn.Linear(n_embd, vocab_size)
        # - 最后一行调用 self.apply(self._init_weights)，让初始 loss 接近 ln(vocab_size)
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)])
        self.ln = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        # 已写好：线性层和 embedding 的权重用小的正态分布初始化（GPT-2 的做法），偏置置 0
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        """idx: (B, T)，T ≤ block_size。返回 (logits, loss)，logits 是 (B, T, vocab_size)。

        1. token embedding (B, T, C) + position embedding (T, C)，位置编号用 torch.arange(T, device=...)
        2. 依次经过所有 Block、最后的 LayerNorm、lm_head
        3. 有 targets 时算交叉熵（和 Day 3 一样，返回的 logits 保持三维）
        """
        B, T = idx.shape
        x = self.token_embedding(idx) + self.position_embedding(torch.arange(T, device=idx.device))
        x = self.blocks(x)
        x = self.ln(x)
        logits = self.lm_head(x) # (B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            loss = F.cross_entropy(logits.view(B*T, -1), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        """和 Day 3 的 generate 一样，只多一步：

        position_embedding 只有 block_size 个位置，所以每轮前向之前，
        要把 idx 截成最后 block_size 个 token 再送进模型。
        """
        for _ in range(max_new_tokens):
            x = idx[:, -self.block_size:] # (B, T)
            logits, _ = self(x) # (B, T, vocab_size)
            logits = logits[:, -1, :] # (B, vocab_size)
            p = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(p, num_samples=1) # (B, 1)
            idx = torch.cat([idx, idx_next], dim=-1)
        return idx

# ----------------------------------------------------------------------
# 训练（已写好）
# ----------------------------------------------------------------------


@torch.no_grad()
def estimate_loss(model, splits):
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            x, y = get_batch(data, BATCH_SIZE, BLOCK_SIZE)
            _, loss = model(x.to(DEVICE), y.to(DEVICE))
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def train():
    torch.manual_seed(1337)
    data = torch.tensor(encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    splits = {"train": data[:n], "val": data[n:]}

    model = GPT(VOCAB_SIZE, N_EMBD, N_HEAD, N_LAYER, BLOCK_SIZE, DROPOUT).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    print(f"参数量 {sum(p.numel() for p in model.parameters()):,}，device={DEVICE}，ln({VOCAB_SIZE}) = {math.log(VOCAB_SIZE):.4f}")

    t0 = time.time()
    for step in range(MAX_STEPS + 1):
        if step % EVAL_INTERVAL == 0:
            losses = estimate_loss(model, splits)
            print(
                f"step {step:>5}: train loss {losses['train']:.4f}  val loss {losses['val']:.4f}"
                f"  ({time.time() - t0:.0f}s)"
            )
        if step == MAX_STEPS:
            break
        x, y = get_batch(splits["train"], BATCH_SIZE, BLOCK_SIZE)
        _, loss = model(x.to(DEVICE), y.to(DEVICE))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    model.eval()
    start = torch.zeros((1, 1), dtype=torch.long, device=DEVICE)
    print("\n生成 500 个字符：\n" + decode(model.generate(start, 500)[0].tolist()))


# ======================================================================
# 检查代码，不用改
# ======================================================================

C, H, BS = 32, 4, 16  # 检查用的小尺寸：n_embd、n_head、block_size


def _n_params(m):
    return sum(p.numel() for p in m.parameters())


def _check_causal(m, x):
    """改动第 5 个位置之后的输入，前 5 个位置的输出不应该变。"""
    out = m(x)
    x2 = x.clone()
    x2[:, 5:] = torch.randn_like(x2[:, 5:]) if x.is_floating_point() else torch.randint_like(x2[:, 5:], VOCAB_SIZE)
    out2 = m(x2)
    out, out2 = (out[0], out2[0]) if isinstance(out, tuple) else (out, out2)
    assert torch.allclose(out2[:, :5], out[:, :5], atol=1e-5), "改了未来的输入，过去的输出变了：因果遮罩有问题"


def _check_device(run):
    try:
        run()
    except RuntimeError as e:
        if "device" in str(e):
            raise AssertionError("输入不在 CPU 上时报设备不一致：新建的张量要放到和输入相同的设备上") from None
        raise


def _check_head():
    torch.manual_seed(0)
    head = Head(C, 8, BS, dropout=0.0).eval()
    assert "tril" in dict(head.named_buffers()), "需要用 register_buffer 注册一个叫 tril 的 buffer"
    assert "tril" not in dict(head.named_parameters()), "tril 不应该是参数"
    assert any(isinstance(m, nn.Dropout) for m in head.modules()), "需要一个 nn.Dropout"
    x = torch.randn(2, 10, C)
    out = head(x)
    assert out.shape == (2, 10, 8), f"输出形状 {tuple(out.shape)}，应该是 (2, 10, 8)"
    with torch.no_grad():
        ref = F.scaled_dot_product_attention(head.query(x), head.key(x), head.value(x), is_causal=True)
    assert torch.allclose(out, ref, atol=1e-5), "数值和标准注意力不一致"
    _check_causal(head, x)
    _check_device(lambda: Head(C, 8, BS, 0.0).to("meta")(torch.randn(2, 10, C, device="meta")))


def _check_mha():
    torch.manual_seed(0)
    mha = MultiHeadAttention(C, H, BS, dropout=0.0).eval()
    heads = [m for m in mha.modules() if isinstance(m, Head)]
    assert len(heads) == H, f"应该有 {H} 个 Head 被注册成子模块，找到 {len(heads)} 个（是不是用了普通列表？）"
    expected = H * 3 * C * (C // H) + (C * C + C)
    assert _n_params(mha) == expected, f"参数量 {_n_params(mha)}，应该是 {expected}（{H} 个头的 qkv + 输出投影）"
    x = torch.randn(2, 10, C)
    out = mha(x)
    assert out.shape == (2, 10, C), f"输出形状 {tuple(out.shape)}，应该是 (2, 10, {C})"
    _check_causal(mha, x)


def _check_ffn():
    ffn = FeedForward(C, dropout=0.0).eval()
    expected = (C * 4 * C + 4 * C) + (4 * C * C + C)
    assert _n_params(ffn) == expected, f"参数量 {_n_params(ffn)}，应该是 {expected}"
    x = torch.randn(2, 10, C)
    out = ffn(x)
    assert out.shape == (2, 10, C), f"输出形状 {tuple(out.shape)}，应该是 (2, 10, {C})"
    # 每个位置独立计算：单独算第 3 个位置，结果应该一样
    assert torch.allclose(ffn(x[:, 3:4]), out[:, 3:4], atol=1e-5), "FFN 不应该在位置之间交换信息"


def _check_block():
    torch.manual_seed(0)
    block = Block(C, H, BS, dropout=0.0).eval()
    for name in ("sa", "ffwd", "ln1", "ln2"):
        assert hasattr(block, name), f"需要一个叫 {name} 的属性"
    assert isinstance(block.ln1, nn.LayerNorm) and isinstance(block.ln2, nn.LayerNorm), "ln1、ln2 应该是 nn.LayerNorm"
    x = torch.randn(2, 10, C)
    out = block(x)
    assert out.shape == (2, 10, C), f"输出形状 {tuple(out.shape)}，应该是 (2, 10, {C})"
    _check_causal(block, x)
    # 残差检查：把两个子层最后一个线性层的权重和偏置都置 0，子层输出全是 0，Block 应该原样输出 x
    assert isinstance(getattr(block.sa, "proj", None), nn.Linear), "多头注意力需要一个叫 proj 的输出投影"
    with torch.no_grad():
        ffwd_last = [l for l in block.ffwd.modules() if isinstance(l, nn.Linear)][-1]
        for lin in (block.sa.proj, ffwd_last):
            lin.weight.zero_()
            if lin.bias is not None:
                lin.bias.zero_()
    assert torch.allclose(block(x), x, atol=1e-6), "子层输出为 0 时，Block 应该原样输出 x：残差连接写对了吗？"


def _check_gpt():
    torch.manual_seed(0)
    model = GPT(VOCAB_SIZE, C, H, 2, BS, dropout=0.0).eval()
    idx = torch.randint(0, VOCAB_SIZE, (4, BS))
    targets = torch.randint(0, VOCAB_SIZE, (4, BS))
    logits, loss = model(idx)
    assert logits.shape == (4, BS, VOCAB_SIZE), f"logits 形状 {tuple(logits.shape)}，应该是 (4, {BS}, {VOCAB_SIZE})"
    assert loss is None, "没有 targets 时 loss 应该是 None"
    logits, loss = model(idx, targets)
    ref = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1))
    assert logits.shape == (4, BS, VOCAB_SIZE), "有 targets 时，返回的 logits 也应该保持三维"
    assert torch.allclose(loss, ref), "loss 计算不对"
    ln_v = math.log(VOCAB_SIZE)
    assert abs(loss.item() - ln_v) < 0.1, (
        f"初始 loss = {loss.item():.3f}，应该接近 ln({VOCAB_SIZE}) = {ln_v:.3f}：是不是忘了调用 self.apply(self._init_weights)？"
    )
    _check_causal(model, idx)

    # 位置编码：交换前两个字符，最后一个位置的输出应该变。
    # 没有位置编码时，1 层模型最后一个位置只看「前面有哪些字符」，不看顺序。
    # （用 1 层是因为多层时，因果遮罩本身也会间接泄露位置信息）
    torch.manual_seed(0)
    m = GPT(VOCAB_SIZE, C, H, 1, BS, dropout=0.0).eval()
    for p in m.parameters():  # 放大初始化，让差异足够明显
        nn.init.normal_(p, std=0.5) if p.dim() > 1 else None
    a = torch.tensor([[1, 2, 3, 4]])
    b = torch.tensor([[2, 1, 3, 4]])
    assert not torch.allclose(m(a)[0][:, -1], m(b)[0][:, -1], atol=1e-4), "交换字符顺序后输出不变：位置编码加上了吗？"

    out = model.generate(torch.zeros((1, 1), dtype=torch.long), 2 * BS)
    assert out.shape == (1, 1 + 2 * BS), f"generate 输出形状 {tuple(out.shape)}，应该是 (1, {1 + 2 * BS})"
    _check_device(lambda: GPT(VOCAB_SIZE, C, H, 2, BS, 0.0).to("meta")(torch.zeros((2, 8), dtype=torch.long, device="meta")))


CHECKS = [
    ("练习 1  单个注意力头", _check_head),
    ("练习 2  多头注意力", _check_mha),
    ("练习 3  前馈网络", _check_ffn),
    ("练习 4  Transformer Block", _check_block),
    ("练习 5  完整的 GPT", _check_gpt),
]


def run_checks():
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
    run_checks() if "--check" in sys.argv else train()

# 视频里的完整配置：BATCH_SIZE=64, BLOCK_SIZE=256, N_EMBD=384, N_HEAD=6, N_LAYER=6, DROPOUT=0.2,
# MAX_STEPS=5000, LR=3e-4，约 1000 万参数，验证集 loss 约 1.48。在 A800 上十几分钟，在 Mac 上会很慢。
