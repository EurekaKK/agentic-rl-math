"""Day 3：字符级 bigram 语言模型。

先运行检查，全部通过后再训练：
    .venv/bin/python learn/day03_gpt/bigram.py --check
    .venv/bin/python learn/day03_gpt/bigram.py
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

DATA_PATH = Path(__file__).parent / "data" / "input.txt"
BATCH_SIZE = 32
BLOCK_SIZE = 8  # 上下文长度：每个样本最多看前面多少个字符
MAX_STEPS = 3000
LR = 1e-2
EVAL_INTERVAL = 500
EVAL_ITERS = 200
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

text = DATA_PATH.read_text(encoding="utf-8")
chars = sorted(set(text))  # 数据集里出现过的所有字符，就是词表
VOCAB_SIZE = len(chars)

# ----------------------------------------------------------------------
# 练习 1：字符级分词器
# ----------------------------------------------------------------------

# TODO：建两个映射表，字符 → 编号（stoi），编号 → 字符（itos）
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i :ch for i, ch in enumerate(chars)}


def encode(s):
    """字符串 → 编号列表，比如 "hi" → [46, 47]"""
    return [stoi[ch] for ch in s]


def decode(ids):
    """编号列表 → 字符串，是 encode 的逆操作"""
    return ''.join([itos[i] for i in ids])


# ----------------------------------------------------------------------
# 练习 2：随机取一个 batch
# ----------------------------------------------------------------------


def get_batch(data, batch_size, block_size):
    """data：整个数据集编码后的一维张量。

    随机选 batch_size 个起点，每个起点切出连续的 block_size 个字符作为 x，
    y 是 x 向右错一位，y[b, t] 是 x[b, 0..t] 之后应该出现的下一个字符。
    返回 (x, y)，形状都是 (batch_size, block_size)。

    想一想：起点的取值范围是多少，才能保证 y 不越界？（torch.randint 的上界是开区间）
    """
    idx = torch.randint(len(data) - block_size, (batch_size, ))
    x = torch.stack([data[i:i+block_size] for i in idx])
    y = torch.stack([data[i+1:i+1+block_size] for i in idx])
    return x, y

# ----------------------------------------------------------------------
# 练习 3：bigram 模型
# ----------------------------------------------------------------------


class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # 一个 (vocab_size, vocab_size) 的 nn.Embedding。
        # 第 i 行的含义：当前字符是 i 时，下一个字符的 logits（分数）。
        self.embedding = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        """idx: (B, T) 的字符编号。

        返回 (logits, loss)：logits 的形状是 (B, T, C)，C 是词表大小。
        有 targets (B, T) 时算交叉熵 loss，否则 loss 为 None。

        F.cross_entropy 要求输入是 (N, C) 和 (N,)，怎么把 (B, T, C) 和 (B, T) 变过去？
        （只为算 loss 变形，返回的 logits 保持 (B, T, C)）
        """
        logits = self.embedding(idx) # (B, T, C)

        if targets is None:
            loss = None
        
        else:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B*T, C), targets.view(-1))
        
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        """idx: (B, T)，在后面续写 max_new_tokens 个字符，返回 (B, T + max_new_tokens)。

        每一轮：前向 → 只取最后一个位置的 logits → softmax 变成概率 → torch.multinomial 采样一个字符
        → 拼接到 idx 后面（torch.cat）。
        """
        for _ in range(max_new_tokens):
            logits, _ = self(idx) # (B, T, C)
            logits = logits[:, -1, :] # (B, C) C = vocab_size
            p = F.softmax(logits, dim=1)
            idx_next = torch.multinomial(p, num_samples=1) # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


# ----------------------------------------------------------------------
# 训练（已写好）
# ----------------------------------------------------------------------


@torch.no_grad()
def estimate_loss(model, splits):
    """在训练集和验证集上各随机取 EVAL_ITERS 个 batch 求平均 loss，比单个 batch 的 loss 更稳定。"""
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
    n = int(0.9 * len(data))  # 前 90% 训练，后 10% 验证
    splits = {"train": data[:n], "val": data[n:]}

    model = BigramLanguageModel(VOCAB_SIZE).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    print(f"词表大小 {VOCAB_SIZE}，参数量 {sum(p.numel() for p in model.parameters()):,}，device={DEVICE}")

    for step in range(MAX_STEPS + 1):
        if step % EVAL_INTERVAL == 0:
            losses = estimate_loss(model, splits)
            print(f"step {step:>5}: train loss {losses['train']:.4f}  val loss {losses['val']:.4f}")
        if step == MAX_STEPS:
            break
        x, y = get_batch(splits["train"], BATCH_SIZE, BLOCK_SIZE)
        _, loss = model(x.to(DEVICE), y.to(DEVICE))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    start = torch.zeros((1, 1), dtype=torch.long, device=DEVICE)  # 编号 0 是换行符
    print("\n生成 300 个字符：\n" + decode(model.generate(start, 300)[0].tolist()))


# ======================================================================
# 检查代码，不用改
# ======================================================================


def _check_tokenizer():
    sample = text[:1000]
    ids = encode(sample)
    assert len(stoi) == len(itos) == VOCAB_SIZE == 65, f"词表应该有 65 个字符，stoi 有 {len(stoi)} 个"
    assert isinstance(ids, list) and all(isinstance(i, int) for i in ids), "encode 应该返回 int 列表"
    assert all(0 <= i < VOCAB_SIZE for i in ids), "编号超出了词表范围"
    assert decode(ids) == sample, "decode(encode(s)) 没有还原出原来的字符串"
    assert encode("a") != encode("b"), "不同字符的编号应该不同"


def _check_get_batch():
    # 用 0, 1, 2, ... 当数据，这样每一行 x 都应该是连续整数，y 刚好每个都大 1
    data = torch.arange(100)
    x, y = get_batch(data, 4, 8)
    assert x.shape == y.shape == (4, 8), f"x 形状 {tuple(x.shape)}，y 形状 {tuple(y.shape)}，都应该是 (4, 8)"
    assert torch.equal(x[:, 1:] - x[:, :-1], torch.ones(4, 7, dtype=x.dtype)), "x 的每一行应该是数据里连续的一段"
    assert torch.equal(y, x + 1), "y 应该是 x 向右错一位"
    # 边界：数据长度为 block_size + 2 时，合法起点只有 0 和 1，两个都应该能取到，且不越界
    data = torch.arange(10)
    starts = set()
    for _ in range(200):
        x, y = get_batch(data, 2, 8)
        starts.update(x[:, 0].tolist())
    assert starts == {0, 1}, f"数据长度 10、block_size 8 时，起点应该只能是 0 或 1，实际取到了 {sorted(starts)}"


def _check_model():
    torch.manual_seed(0)
    model = BigramLanguageModel(VOCAB_SIZE)
    idx = torch.randint(0, VOCAB_SIZE, (4, 8))
    targets = torch.randint(0, VOCAB_SIZE, (4, 8))

    logits, loss = model(idx)
    assert logits.shape == (4, 8, VOCAB_SIZE), f"logits 形状 {tuple(logits.shape)}，应该是 (4, 8, {VOCAB_SIZE})"
    assert loss is None, "没有 targets 时 loss 应该是 None"

    logits, loss = model(idx, targets)
    assert logits.shape == (4, 8, VOCAB_SIZE), "有 targets 时，返回的 logits 也应该保持 (B, T, C)"
    ref = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1))
    assert loss is not None and loss.dim() == 0, "有 targets 时 loss 应该是标量"
    assert torch.allclose(loss, ref), f"loss = {loss.item():.4f}，应该是 {ref.item():.4f}"

    out = model.generate(torch.zeros((2, 3), dtype=torch.long), 20)
    assert out.shape == (2, 23), f"generate 输出形状 {tuple(out.shape)}，应该是 (2, 23)"
    assert torch.equal(out[:, :3], torch.zeros((2, 3), dtype=torch.long)), "generate 不应该修改原有的前缀"
    assert out.min() >= 0 and out.max() < VOCAB_SIZE, "生成的编号超出了词表范围"


CHECKS = [
    ("练习 1  字符级分词器", _check_tokenizer),
    ("练习 2  随机取 batch", _check_get_batch),
    ("练习 3  bigram 模型", _check_model),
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
