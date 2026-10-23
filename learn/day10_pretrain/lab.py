"""Day 10：拿实验验证读预训练脚本时得出的结论。

对照的代码：
- third_party/minimind/trainer/train_pretrain.py（训练循环）
- third_party/minimind/trainer/trainer_utils.py（get_lr）
- third_party/minimind/dataset/lm_dataset.py 第 40–58 行（PretrainDataset）

写完下面 5 个函数（把 raise NotImplementedError 换成你的实现），然后运行：
    .venv/bin/python learn/day10_pretrain/lab.py

全部在 CPU 上跑。练习 4 用到的数据样本 data/pretrain_sample2k.jsonl 是预训练数据的前 2000 行，
已经下载好了（data/ 在 .gitignore 里，不进仓库）。
"""

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party" / "minimind"))

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM  # noqa: E402

FIG_DIR = ROOT / "notes" / "figures"
SAMPLE_PATH = ROOT / "data" / "pretrain_sample2k.jsonl"
TOKENIZER_PATH = ROOT / "third_party" / "minimind" / "model"


# ----------------------------------------------------------------------
# 练习 1：学习率调度
# ----------------------------------------------------------------------


def minimind_lr(step: int, total_steps: int, lr: float) -> float:
    """不看 trainer_utils.py，凭读过的印象重写 MiniMind 的 get_lr。写完 main 会和原版逐点对比。"""
    return lr * (0.1 + 0.45 * (1 + math.cos(math.pi * step / total_steps))) # 这里就固定了min_ratio = 0.1了


def warmup_cosine_lr(step: int, total_steps: int, lr: float, warmup_steps: int, min_ratio: float = 0.1) -> float:
    """大多数 LLM 训练用的调度：前 warmup_steps 步从 0 线性升到 lr，之后按余弦从 lr 降到 lr * min_ratio。

    要求：step = warmup_steps 时恰好是 lr，step = total_steps 时恰好是 lr * min_ratio。
    """
    if step < warmup_steps:
        return lr * step / warmup_steps

    return lr * (min_ratio + (1 - min_ratio) / 2 * (1 + math.cos(math.pi * (step - warmup_steps) / (total_steps  - warmup_steps))))

# ----------------------------------------------------------------------
# 练习 2：梯度累积
# ----------------------------------------------------------------------


def grad_accum_max_diff(model: MiniMindForCausalLM, input_ids: torch.Tensor, labels: torch.Tensor, accum: int) -> float:
    """比较两种算梯度的方式，返回两组梯度（所有参数）的最大绝对误差。

    - 方式 A：整个 batch 一次前向，loss.backward()
    - 方式 B：把 batch 切成 accum 份，每份前向后 (loss / accum).backward()，梯度累加起来
      （和 train_pretrain.py 第 33–38 行一样）

    提示：每种方式开始前先 model.zero_grad()；用 p.grad.clone() 把方式 A 的梯度存下来再做方式 B。
    """
    model.zero_grad()
    lossA = model(input_ids, labels = labels).loss
    lossA.backward()
    gradA = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    ids_chunk = torch.chunk(input_ids, accum, dim=0)
    labels_chunk = torch.chunk(labels, accum, dim=0)
    for ids, label in zip(ids_chunk, labels_chunk):
        lossB = model(ids, labels = label).loss
        (lossB / accum).backward()
    max_diff = 0.0
    for ga, gb in zip(gradA, [p.grad for p in model.parameters()]):
        max_diff = max(max_diff, (ga - gb).abs().max().item())
    return max_diff

# ----------------------------------------------------------------------
# 练习 3：bf16 和 fp16
# ----------------------------------------------------------------------


def dtype_probe() -> dict[str, dict[str, float]]:
    """对 float32、bfloat16、float16 三种类型，各算下面三个数，返回 {类型名: {指标名: 值}}：

    - "max"：torch.finfo 给出的最大值
    - "tiny_grad"：把 1e-8（一个很小的梯度）转成这个类型再转回 float32 后的值
    - "one_plus"：1.0 + 1e-3 在这个类型下的结果（两个数都先转成这个类型再相加），转回 float32

    看结果想清楚：为什么 fp16 训练要 GradScaler，bf16 不用？bf16 又差在哪？
    """
    ans = {}
    ans["float32"] = {}
    ans["float32"]["max"] = torch.finfo(torch.float32).max
    ans["float32"]["tiny_grad"] = torch.tensor(1e-8).to(torch.float32).float().item()
    ans["float32"]["one_plus"] = (torch.tensor(1.0).to(torch.float32) + torch.tensor(1e-3).to(torch.float32)).float().item()
    ans["bfloat16"] = {}
    ans["bfloat16"]["max"] = torch.finfo(torch.bfloat16).max
    ans["bfloat16"]["tiny_grad"] = torch.tensor(1e-8).to(torch.bfloat16).float().item()
    ans["bfloat16"]["one_plus"] = (torch.tensor(1.0).to(torch.bfloat16) + torch.tensor(1e-3).to(torch.bfloat16)).float().item()
    ans["float16"] = {}
    ans["float16"]["max"] = torch.finfo(torch.float16).max
    ans["float16"]["tiny_grad"] = torch.tensor(1e-8).to(torch.float16).float().item()
    ans["float16"]["one_plus"] = (torch.tensor(1.0).to(torch.float16) + torch.tensor(1e-3).to(torch.float16)).float().item()
    return ans


# ----------------------------------------------------------------------
# 练习 4：padding 浪费了多少算力，packing 能省多少
# ----------------------------------------------------------------------


def padding_utilization(token_lists: list[list[int]], max_len: int) -> tuple[float, float]:
    """按 PretrainDataset 的做法（加 bos、eos，截断到 max_len，再 pad 到 max_len）处理每条样本。

    返回 (有效 token 占比, 被截断的样本占比)。有效 token = 不是 pad 的 token。
    token_lists 里是还没加 bos、eos 的 token 编号。
    """
    B = len(token_lists)
    need_pad, need_truncated = 0, 0
    for token_list in token_lists:
        need_pad += max_len - 2 - min(len(token_list), max_len - 2)
        need_truncated += len(token_list) > (max_len - 2)
    return 1.0 - need_pad / (B * max_len), need_truncated / B


def pack_sequences(token_lists: list[list[int]], max_len: int, bos_id: int, eos_id: int) -> torch.Tensor:
    """packing：每条样本加上 bos、eos 后首尾相接拼成一条长序列，再切成长度为 max_len 的块。

    返回形状 (N, max_len) 的 LongTensor，最后不满 max_len 的尾巴丢掉。
    这样没有 pad，也不截断任何样本（长样本会被切到相邻的两块里）。
    """
    seq = list()
    for token_list in token_lists:
        seq.extend([bos_id] + token_list + [eos_id])
    N = len(seq) // max_len
    return torch.tensor(seq[:N * max_len]).long().view(N, max_len)


# ----------------------------------------------------------------------
# 练习 5：MFU（模型算力利用率）
# ----------------------------------------------------------------------


def estimate_mfu(n_params: float, tokens_per_step: int, seconds_per_step: float, peak_flops: float) -> float:
    """用「训练 FLOPs ≈ 6 × 参数量 × token 数」估算 MFU = 实际达到的 FLOPs/s ÷ 峰值 FLOPs/s。

    6 = 前向 2（每个参数一次乘加）+ 反向 4（对激活、对权重各求一次梯度）。
    """
    return 6 * n_params * tokens_per_step / seconds_per_step / peak_flops


# ----------------------------------------------------------------------
# 下面不用改
# ----------------------------------------------------------------------


def main() -> None:
    torch.manual_seed(0)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("== 练习 1：学习率调度 ==")
    from trainer.trainer_utils import get_lr

    total, lr = 1000, 5e-4
    diff = max(abs(minimind_lr(s, total, lr) - get_lr(s, total, lr)) for s in range(total + 1))
    print(f"和 get_lr 的最大误差：{diff:.2e}（应为 0）")
    steps = list(range(total + 1))
    plt.figure(figsize=(6, 3.5))
    plt.plot(steps, [minimind_lr(s, total, lr) for s in steps], label="MiniMind get_lr")
    plt.plot(steps, [warmup_cosine_lr(s, total, lr, warmup_steps=50) for s in steps], label="warmup 50 + cosine")
    plt.xlabel("step")
    plt.ylabel("lr")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "day10_lr.png", dpi=120)
    print(f"曲线保存到 {FIG_DIR / 'day10_lr.png'}")
    print(f"warmup_cosine_lr 在 step=0/50/1000：{[warmup_cosine_lr(s, total, lr, 50) for s in (0, 50, 1000)]}")

    print("\n== 练习 2：梯度累积 ==")
    cfg = MiniMindConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    model = MiniMindForCausalLM(cfg).double()  # 用 float64，排除浮点误差的干扰
    input_ids = torch.randint(3, cfg.vocab_size, (8, 32))
    labels = input_ids.clone()
    print(f"(a) 每条样本都没有 pad：最大误差 {grad_accum_max_diff(model, input_ids, labels, accum=4):.2e}")
    labels_padded = labels.clone()
    labels_padded[:2, 4:] = -100  # 前 2 条只有 4 个有效 token，相当于大部分是 pad
    print(f"(b) 有的样本大部分是 pad：最大误差 {grad_accum_max_diff(model, input_ids, labels_padded, accum=4):.2e}")

    print("\n== 练习 3：bf16 和 fp16 ==")
    for name, vals in dtype_probe().items():
        print(f"{name:>9}: " + ", ".join(f"{k}={v:.6g}" for k, v in vals.items()))

    print("\n== 练习 4：padding 和 packing ==")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(TOKENIZER_PATH))
    texts = [json.loads(line)["text"] for line in SAMPLE_PATH.open()]
    token_lists = [tok(t, add_special_tokens=False).input_ids for t in texts]
    util, trunc = padding_utilization(token_lists, max_len=340)
    print(f"padding：有效 token 占 {util:.1%}，{trunc:.1%} 的样本被截断")
    packed = pack_sequences(token_lists, 340, tok.bos_token_id, tok.eos_token_id)
    total_tokens = sum(len(t) + 2 for t in token_lists)
    print(f"packing：{len(token_lists)} 条样本 → {packed.shape[0]} 块，形状 {tuple(packed.shape)}，"
          f"保留了 {packed.numel() / total_tokens:.1%} 的 token（应接近 100%）")
    print(f"同样的数据，padding 要 {len(token_lists)} 行，packing 只要 {packed.shape[0]} 行")

    print("\n== 练习 5：MFU ==")
    # 实测：A800 上 batch 32、max_seq_len 340，一个 epoch 39695 步约 47 分钟
    mfu = estimate_mfu(n_params=63.9e6, tokens_per_step=32 * 340, seconds_per_step=47 * 60 / 39695,
                       peak_flops=312e12)
    print(f"MFU ≈ {mfu:.1%}（按 bf16 峰值 312 TFLOPS 算）")


if __name__ == "__main__":
    main()
