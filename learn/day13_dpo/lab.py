"""Day 13：DPO——reference model、β、隐式 reward。

对照的代码：
- third_party/minimind/trainer/train_dpo.py（logits_to_log_probs、dpo_loss、训练循环、ref_model）
- third_party/minimind/dataset/lm_dataset.py 第 125 行起（DPODataset：chosen/rejected 怎么拼、mask 怎么生成）

写完下面 5 组函数（把 raise NotImplementedError 换成你的实现），然后运行：
    .venv/bin/python learn/day13_dpo/lab.py

全部在 CPU 上跑。用到的东西（都不进仓库）：
- checkpoints/minimind/full_sft_768.pth：Day 11 的全参 SFT 权重，DPO 的起点，也是 reference model
- checkpoints/minimind/dpo_768.pth：默认学习率 4e-8 跑出来的 DPO 权重
- checkpoints/minimind/dpo_lr1e-6_768.pth：学习率 1e-6 跑出来的 DPO 权重
- data/dpo_sample2k.jsonl：DPO 数据随机抽的 2000 对，可以拿来看数据格式
- data/day13-dpo-lr4e-8.log、data/day13-dpo-lr1e-6.log：两次训练的日志
"""

import random
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party" / "minimind"))

from transformers import AutoTokenizer, PreTrainedTokenizerBase  # noqa: E402

from dataset.lm_dataset import DPODataset  # noqa: E402
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM  # noqa: E402

TOKENIZER_PATH = ROOT / "third_party" / "minimind" / "model"
CKPT_DIR = ROOT / "checkpoints" / "minimind"
DATA_PATH = ROOT / "data" / "dpo_sample2k.jsonl"
LOGS = {
    "lr=4e-8": ROOT / "data" / "day13-dpo-lr4e-8.log",
    "lr=1e-6": ROOT / "data" / "day13-dpo-lr1e-6.log",
}
POLICIES = {
    "lr=4e-8": CKPT_DIR / "dpo_768.pth",
    "lr=1e-6": CKPT_DIR / "dpo_lr1e-6_768.pth",
}
FIGURE_PATH = ROOT / "notes" / "figures" / "day13_dpo_rewards.png"


# ----------------------------------------------------------------------
# 练习 1：DPO loss 的数学
# ----------------------------------------------------------------------


def sequence_logps(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """返回每条序列「回答部分」的对数概率之和 log π(y|x)，形状 (batch,)。

    logits: (batch, seq_len, vocab)，labels: (batch, seq_len)，mask: (batch, seq_len)，
    labels 和 mask 已经错开一位（和 DPODataset 返回的 y、mask 一样），不用再 shift。

    提示：log_softmax → 按 labels 取出对应 token 的 log 概率 → 乘 mask → 按序列求和。
    想一想：为什么是「求和」而不是「求平均」？（MiniMind 和原论文都是求和）
    """
    log_probs = F.log_softmax(logits, dim=-1) # (B, T, V)
    log_probs_per_token = torch.gather(log_probs, dim=-1, index=labels.unsqueeze(dim=-1)).squeeze(dim=-1) # (B, T)
    return (log_probs_per_token * mask).sum(dim=-1)


def dpo_loss(
    policy_chosen: torch.Tensor,
    policy_rejected: torch.Tensor,
    ref_chosen: torch.Tensor,
    ref_rejected: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """输入都是 sequence_logps 的结果，形状 (n_pairs,)。返回 (loss, chosen_rewards, rejected_rewards)。

    - 隐式 reward：r(x, y) = β · (log π(y|x) − log π_ref(y|x))
    - loss = −log σ(r_chosen − r_rejected)，对 batch 取平均
    - 两个 reward 返回前 detach，只用来观察

    提示：−log σ(z) 用 F.logsigmoid 写，别写 torch.log(torch.sigmoid(z))。想一想为什么。
    """
    policy_logps = policy_chosen - policy_rejected
    ref_logps = ref_chosen - ref_rejected
    loss = -F.logsigmoid(beta * (policy_logps - ref_logps))
    chosen_rewards = beta * (policy_chosen - ref_chosen).detach()
    rejected_rewards = beta * (policy_rejected - ref_rejected).detach()
    return loss.mean(), chosen_rewards, rejected_rewards
# ----------------------------------------------------------------------
# 练习 2：DPO 的梯度——它在「推」哪些样本
# ----------------------------------------------------------------------


def dpo_grad_coef(margin: torch.Tensor, beta: float) -> torch.Tensor:
    """margin = (log π_c − log π_ref_c) − (log π_r − log π_ref_r)，即没乘 β 的 reward 差。

    loss = −log σ(β · margin)。返回 ∂loss/∂margin 的解析式（自己推，不要用 autograd）。

    提示：σ'(z) = σ(z)(1 − σ(z))，以及 1 − σ(z) = σ(−z)。
    推完想一想：margin 很大（模型已经分得很开）和 margin < 0（模型把顺序搞反了）时，系数分别多大？
    """
    return -beta * F.sigmoid(-beta * margin)


# ----------------------------------------------------------------------
# 练习 3：在真实模型上算隐式 reward
# ----------------------------------------------------------------------


@torch.no_grad()
def pair_rewards(
    policy: MiniMindForCausalLM,
    ref: MiniMindForCausalLM,
    batch: dict[str, torch.Tensor],
    beta: float,
) -> dict[str, torch.Tensor]:
    """batch 是 DPODataset 的输出拼成的 batch（键：x_chosen、y_chosen、mask_chosen、x_rejected、…）。

    返回一个 dict，每个值形状都是 (n_pairs,)：
    - "chosen_reward"、"rejected_reward"：β · (log π − log π_ref)
    - "policy_chosen_logp"、"ref_chosen_logp"：chosen 回答在 policy / ref 下的 log 概率之和
      （用来看 chosen 本身的概率是升了还是降了）

    提示：可以像 train_dpo.py 一样把 chosen 和 rejected 沿 batch 维 cat 起来一次前向，
    也可以分开前向；用你练习 1 写的 sequence_logps。
    """
    policy_chosen_logits = policy(batch["x_chosen"]).logits
    policy_rejected_logits = policy(batch["x_rejected"]).logits
    ref_chosen_logits = ref(batch["x_chosen"]).logits
    ref_rejected_logits = ref(batch["x_rejected"]).logits
    policy_chosen = sequence_logps(policy_chosen_logits, batch["y_chosen"], batch["mask_chosen"])
    policy_rejected = sequence_logps(policy_rejected_logits, batch["y_rejected"], batch["mask_rejected"])
    ref_chosen = sequence_logps(ref_chosen_logits, batch["y_chosen"], batch["mask_chosen"])
    ref_rejected = sequence_logps(ref_rejected_logits, batch["y_rejected"], batch["mask_rejected"])
    chosen_rewards = beta * (policy_chosen - ref_chosen)
    rejected_rewards = beta * (policy_rejected - ref_rejected)
    return {
        "chosen_reward": chosen_rewards,
        "rejected_reward": rejected_rewards,
        "policy_chosen_logp": policy_chosen,
        "ref_chosen_logp": ref_chosen,
    }
# ----------------------------------------------------------------------
# 练习 4：从训练日志里读出 reward 曲线
# ----------------------------------------------------------------------


def parse_log(path: Path) -> dict[str, list[float]]:
    """解析 train_dpo.py 的日志，返回
        {"step": [...], "loss": [...], "chosen": [...], "rejected": [...], "margin": [...], "acc": [...]}

    日志里每个记录点是两行：
        Epoch:[1/1](300/4292), loss: 0.5791, dpo_loss: 0.5791, ...
          chosen_reward: -0.0029, rejected_reward: -0.3519, margin: 0.3491, reward_acc: 0.750
    第一行取 step 和 dpo_loss，第二行取后 4 个数。日志开头还有别的输出，要跳过。

    提示：用 re.search 分别匹配两种行就行；step 用「(300/4292)」里的 300。
    """
    out: dict[str, list[float]] = {k: [] for k in ["step", "loss", "chosen", "rejected", "margin", "acc"]}
    num = r"(-?[\d.]+)"
    for line in path.read_text().splitlines():
        m = re.search(rf"\((\d+)/\d+\), loss: [\d.]+, dpo_loss: {num}", line)
        if m:
            out["step"].append(int(m[1]))
            out["loss"].append(float(m[2]))
            continue
        m = re.search(rf"chosen_reward: {num}, rejected_reward: {num}, margin: {num}, reward_acc: {num}", line)
        if m:
            for key, value in zip(["chosen", "rejected", "margin", "acc"], m.groups()):
                out[key].append(float(value))
    return out


# ----------------------------------------------------------------------
# 练习 5：SFT vs DPO 的生成对比
# ----------------------------------------------------------------------


def chat(model: MiniMindForCausalLM, tokenizer: PreTrainedTokenizerBase, prompt: str, max_new_tokens: int = 150) -> str:
    """和 Day 12 练习 4 的 chat 一样：chat template + 贪心解码，只返回新生成的部分。直接搬过来就行。"""
    inputs = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)
    inputs = tokenizer(inputs, return_tensors="pt", add_special_tokens=False)
    generated_ids = model.generate(inputs=inputs["input_ids"], do_sample=False, max_new_tokens=max_new_tokens)
    return tokenizer.decode(generated_ids[0][len(inputs["input_ids"][0]):])


# ----------------------------------------------------------------------
# 下面不用改
# ----------------------------------------------------------------------


def load_model(path: Path) -> MiniMindForCausalLM:
    model = MiniMindForCausalLM(MiniMindConfig())
    state_dict = torch.load(path, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)
    return model.float().eval()


def load_pairs(tokenizer: PreTrainedTokenizerBase, n: int, max_length: int = 1024) -> dict[str, torch.Tensor]:
    """取 dpo_sample2k 的前 n 对，按训练时同样的方式编码，拼成一个 batch。

    DPODataset 会把每条 pad 到 max_length；这里再裁掉所有样本都是 padding 的尾部，省 CPU 时间。
    """
    random.seed(0)  # DPODataset 以 80% 概率去掉空的 <think>，固定住
    ds = DPODataset(str(DATA_PATH), tokenizer, max_length=max_length)
    items = [ds[i] for i in range(n)]
    batch = {k: torch.stack([it[k] for it in items]) for k in items[0]}
    pad = tokenizer.pad_token_id
    keep = int(max(
        (batch["x_chosen"] != pad).sum(1).max(),
        (batch["x_rejected"] != pad).sum(1).max(),
    ))
    return {k: v[:, :keep] for k, v in batch.items()}


def plot_curves(curves: dict[str, dict[str, list[float]]], window: int = 25) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def smooth(xs: list[float]) -> list[float]:
        out, acc = [], 0.0
        for i, x in enumerate(xs):
            acc += x
            if i >= window:
                acc -= xs[i - window]
            out.append(acc / min(i + 1, window))
        return out

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for name, c in curves.items():
        line, = axes[0].plot(c["step"], smooth(c["chosen"]), label=f"{name} chosen")
        axes[0].plot(c["step"], smooth(c["rejected"]), "--", color=line.get_color(), label=f"{name} rejected")
        axes[1].plot(c["step"], smooth(c["margin"]), label=name)
        axes[2].plot(c["step"], smooth(c["loss"]), label=name)
    axes[0].axhline(0, color="gray", lw=0.5)
    axes[2].axhline(0.6931, color="gray", lw=0.5, ls=":")
    for ax, title in zip(axes, ["implicit reward", "margin = chosen - rejected", "dpo loss (ln2 = 0.693)"]):
        ax.set_title(f"{title} (moving avg {window})")
        ax.set_xlabel("step")
        ax.legend(fontsize=8)
    fig.tight_layout()
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=120)
    print(f"曲线存到了 {FIGURE_PATH.relative_to(ROOT)}")


def main() -> None:
    torch.manual_seed(0)
    beta = 0.15

    print("== 练习 1：DPO loss ==")
    logits = torch.randn(4, 6, 10)
    labels = torch.randint(0, 10, (4, 6))
    mask = torch.tensor([[0, 0, 1, 1, 1, 0]] * 4)
    ref_logits = logits + 0.3 * torch.randn_like(logits)
    pol = sequence_logps(logits, labels, mask)
    ref = sequence_logps(ref_logits, labels, mask)
    manual = F.log_softmax(logits[0], -1)[torch.arange(6), labels[0]][2:5].sum()
    print(f"sequence_logps 第 0 条：{pol[0].item():.4f}，手算：{manual.item():.4f}")

    # 和 MiniMind 的实现对比：它的 dpo_loss 输入是逐 token 的 log 概率，前一半 chosen、后一半 rejected
    from trainer.train_dpo import dpo_loss as minimind_dpo_loss, logits_to_log_probs

    ref_loss = minimind_dpo_loss(logits_to_log_probs(ref_logits, labels), logits_to_log_probs(logits, labels), mask, beta)[0]
    loss, rc, rr = dpo_loss(pol[:2], pol[2:], ref[:2], ref[2:], beta)
    print(f"你的 loss：{loss.item():.6f}，MiniMind：{ref_loss.item():.6f}")
    same, _, _ = dpo_loss(pol[:2], pol[2:], pol[:2], pol[2:], beta)
    print(f"policy == ref 时 loss = {same.item():.6f}（应该等于 ln2 = {torch.log(torch.tensor(2.0)).item():.6f}）")

    print("\n== 练习 2：梯度系数 ==")
    margins = torch.tensor([-20.0, -5.0, 0.0, 5.0, 20.0], requires_grad=True)
    (-F.logsigmoid(beta * margins)).sum().backward()
    coef = dpo_grad_coef(margins.detach(), beta)
    print(f"{'margin':>8} {'解析':>10} {'autograd':>10}")
    for m, c, g in zip(margins.detach(), coef, margins.grad):
        print(f"{m.item():8.1f} {c.item():10.5f} {g.item():10.5f}")
    for b in (0.05, 0.15, 0.5):
        c0 = dpo_grad_coef(torch.tensor(0.0), b).item()
        c20 = dpo_grad_coef(torch.tensor(20.0), b).item()
        print(f"beta={b}: margin=0 时系数 {c0:.4f}，margin=20 时 {c20:.4f}，比值 {c20 / c0:.3f}")

    tok = AutoTokenizer.from_pretrained(str(TOKENIZER_PATH))
    ref_path = CKPT_DIR / "full_sft_768.pth"
    if not all(p.exists() for p in [ref_path, *POLICIES.values()]):
        print("\n[跳过练习 3、5] 还没有把 DPO 权重拉回本地")
    else:
        print("\n== 练习 3：真实模型上的隐式 reward（32 对，训练数据里抽的） ==")
        batch = load_pairs(tok, 32)
        ref_model = load_model(ref_path)
        for name, path in POLICIES.items():
            r = pair_rewards(load_model(path), ref_model, batch, beta)
            margin = r["chosen_reward"] - r["rejected_reward"]
            d_chosen = r["policy_chosen_logp"] - r["ref_chosen_logp"]
            print(f"[{name}] chosen_reward {r['chosen_reward'].mean():+.3f}，rejected_reward {r['rejected_reward'].mean():+.3f}，"
                  f"margin {margin.mean():+.3f}，acc {(margin > 0).float().mean():.2f}")
            print(f"         chosen 的 log π 平均变化 {d_chosen.mean():+.3f}，其中 {(d_chosen < 0).float().mean():.0%} 的 chosen 概率反而下降了")

    if not all(p.exists() for p in LOGS.values()):
        print("\n[跳过练习 4] 还没有把训练日志拉回本地")
    else:
        print("\n== 练习 4：训练曲线 ==")
        curves = {name: parse_log(path) for name, path in LOGS.items()}
        for name, c in curves.items():
            k = len(c["step"]) // 10
            head = lambda key: sum(c[key][:k]) / k  # noqa: E731
            tail = lambda key: sum(c[key][-k:]) / k  # noqa: E731
            print(f"[{name}] 前 10% → 后 10%：loss {head('loss'):.3f} → {tail('loss'):.3f}，"
                  f"chosen {head('chosen'):+.3f} → {tail('chosen'):+.3f}，rejected {head('rejected'):+.3f} → {tail('rejected'):+.3f}，"
                  f"acc {head('acc'):.2f} → {tail('acc'):.2f}")
        plot_curves(curves)

    if all(p.exists() for p in [ref_path, *POLICIES.values()]):
        print("\n== 练习 5：SFT vs DPO 生成对比 ==")
        prompts = [
            "你是谁？",
            "请推荐几本适合初学者的编程书。",
            "我和朋友吵架了，该怎么办？",
            "How do I make a cup of good coffee?",
        ]
        models = {"SFT": load_model(ref_path), **{f"DPO {n}": load_model(p) for n, p in POLICIES.items()}}
        for p in prompts:
            print(f"\n💬 {p}")
            for name, m in models.items():
                print(f"  [{name}] {chat(m, tok, p)!r}")


if __name__ == "__main__":
    main()
