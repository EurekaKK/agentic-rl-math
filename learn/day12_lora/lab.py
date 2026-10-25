"""Day 12：LoRA——低秩分解、只训练 A/B、合并权重。

对照的代码：
- third_party/minimind/model/model_lora.py（LoRA 类、apply_lora、load/save/merge）
- third_party/minimind/trainer/train_lora.py（冻结参数、优化器、保存）
- third_party/minimind/scripts/convert_model.py 第 105–112 行（合并后导出）

写完下面 4 组函数（把 raise NotImplementedError 换成你的实现），然后运行：
    .venv/bin/python learn/day12_lora/lab.py

全部在 CPU 上跑。用到的东西（都不进仓库）：
- checkpoints/minimind/full_sft_768.pth：Day 11 的全参 SFT 权重（基模）
- checkpoints/minimind/lora_medical_768.pth：今天 LoRA 跑完以后拉回来，练习 3、4 会用到
- data/lora_medical_sample2k.jsonl：医疗 LoRA 数据的前 2000 行，可以拿来看数据格式
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party" / "minimind"))

from transformers import AutoTokenizer, PreTrainedTokenizerBase  # noqa: E402

from model.model_lora import apply_lora, load_lora  # noqa: E402
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM  # noqa: E402

TOKENIZER_PATH = ROOT / "third_party" / "minimind" / "model"
CKPT_DIR = ROOT / "checkpoints" / "minimind"
LORA_PATH = CKPT_DIR / "lora_medical_768.pth"


# ----------------------------------------------------------------------
# 练习 1：在手写的小矩阵上验证 LoRA 的数学
# ----------------------------------------------------------------------


def init_lora(in_features: int, out_features: int, rank: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """按 MiniMind 的初始化方式，返回 (W, A, B)：

    - W：形状 (out_features, in_features)，基模权重。为了看得清楚，用 randn * 0.02 就行
    - A：形状 (rank, in_features)，高斯初始化，std=0.02
    - B：形状 (out_features, rank)，**全 0**

    提示：用 torch.manual_seed(seed) 固定随机性；三个矩阵都用 float32。
    """
    torch.manual_seed(seed)
    W = torch.randn((out_features, in_features), dtype=torch.float32) * 0.02
    A = torch.empty((rank, in_features), dtype=torch.float32).normal_(std=0.02)
    B = torch.zeros((out_features, rank), dtype=torch.float32)
    return W, A, B


def lora_forward(x: torch.Tensor, W: torch.Tensor, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """前向：y = x @ W.T + x @ A.T @ B.T。

    x: (n, in_features)，W: (out, in)，A: (r, in)，B: (out, r)。
    不要用 nn.Linear，直接写矩阵乘法（或者 F.linear）。
    """
    return x @ W.T + x @ A.T @ B.T


def merge_weight(W: torch.Tensor, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """合并：返回 W + B @ A，形状仍然是 (out, in)。

    提示：B @ A 的形状是 (out, r) @ (r, in) = (out, in)，和 W 一样。
    """
    return W + B @ A


def params_full_vs_lora(in_features: int, out_features: int, rank: int) -> tuple[int, int]:
    """返回 (全参数量, LoRA 参数量)。

    全参数量 = in_features * out_features；
    LoRA 有 A、B 两个矩阵，都带 bias=False，所以 = rank * in_features + out_features * rank。
    """
    return in_features * out_features, rank * (in_features + out_features)


# ----------------------------------------------------------------------
# 练习 2：看 MiniMind 到底给哪些层加了 LoRA
# ----------------------------------------------------------------------


def lora_targets(model: MiniMindForCausalLM) -> list[tuple[str, int, int, int]]:
    """model 已经调用过 apply_lora。返回所有挂了 LoRA 的层：

        [(模块名, in_features, out_features, rank), ...]

    提示：遍历 model.named_modules()，找有 `lora` 属性的 nn.Linear。
    模块名要保留完整路径，比如 "model.layers.0.self_attn.q_proj"。
    """
    ans = []
    for name, module in model.named_modules():
        if hasattr(module, "lora"):
            in_f, out_f = module.lora.A.weight.shape[1], module.lora.B.weight.shape[0]
            ans.append((name, in_f, out_f, module.lora.rank))
    return ans

def lora_stats(model: MiniMindForCausalLM) -> dict[str, float]:
    """返回 {"total": 总参数量, "lora": LoRA 参数量, "ratio": LoRA 占比}。

    注意：embed_tokens 和 lm_head 是 tied weights，同一个 tensor 在 parameters() 里只会出现一次，
    所以直接用 model.parameters() 数就行，不要按名字去重。
    """
    total = sum(p.numel() for p in model.parameters())
    lora = 0
    for name, p in model.named_parameters():
        if "lora" in name:
            lora += p.numel()
    return {
        "total": total,
        "lora": lora,
        "ratio": lora / total
    }


# ----------------------------------------------------------------------
# 练习 3：把 LoRA 合并回基模，验证合并前后输出一致
# ----------------------------------------------------------------------


@torch.no_grad()
def merge_into_model(model: MiniMindForCausalLM) -> int:
    """把每个 module.lora 的 B @ A 加进 module.weight，然后拆掉 LoRA 分支。返回合并了几层。

    合并后模型应该和「基模 + LoRA」完全等价，但前向里不再有额外的低秩分支。
    提示：
    1. module.weight.data += module.lora.B.weight.data @ module.lora.A.weight.data
    2. 合并完要把 module 变回普通的 nn.Linear 前向，并把 module.lora 删掉，
       否则 forward_with_lora 会把增量再加一遍。
       可以把 module.forward 换成一个只做 F.linear 的函数，再 `del module.lora`。
    """
    ans = 0
    for name, module in model.named_modules():
        if hasattr(module, "lora"):
            module.weight.data += module.lora.B.weight.data @ module.lora.A.weight.data
            del module.forward # 直接删掉，就能用类原来的
            del module.lora
            ans += 1
    return ans


# ----------------------------------------------------------------------
# 练习 4：基模 vs 基模 + LoRA，看领域数据和通用能力
# ----------------------------------------------------------------------


def chat(model: MiniMindForCausalLM, tokenizer: PreTrainedTokenizerBase, prompt: str, max_new_tokens: int = 120) -> str:
    """用 chat template + 贪心解码，返回新生成部分的文字（保留特殊 token）。

    和 Day 11 练习 4 的 chat 一样，只是这里固定 use_template=True：
    tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                  add_generation_prompt=True, tokenize=False)
    然后 tokenizer(..., return_tensors="pt", add_special_tokens=False)。

    model.generate 返回「输入 + 新生成」，只 decode 新生成的那一段。
    """
    inputs = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)
    inputs = tokenizer(inputs, return_tensors="pt", add_special_tokens=False)
    generated_ids = model.generate(
            inputs=inputs["input_ids"], do_sample=False, max_new_tokens=max_new_tokens
        )
    response = tokenizer.decode(generated_ids[0][len(inputs["input_ids"][0]):])
    return response


# ----------------------------------------------------------------------
# 下面不用改
# ----------------------------------------------------------------------


def load_base() -> MiniMindForCausalLM:
    """加载全参 SFT 基模（还没有挂 LoRA）。"""
    model = MiniMindForCausalLM(MiniMindConfig())
    state_dict = torch.load(CKPT_DIR / "full_sft_768.pth", map_location="cpu")
    model.load_state_dict(state_dict, strict=True)
    return model.float().eval()


def main() -> None:
    torch.manual_seed(0)

    print("== 练习 1：小矩阵上的 LoRA 前向与合并 ==")
    W, A, B = init_lora(768, 768, 16)
    x = torch.randn(4, 768)
    y_lora = lora_forward(x, W, A, B)
    y_merged = x @ merge_weight(W, A, B).T
    print(f"初始时 B=0，LoRA 分支输出全 0：{torch.count_nonzero(y_lora - x @ W.T).item() == 0}")
    print(f"B=0 时合并前后最大误差：{(y_lora - y_merged).abs().max().item():.3e}（这个测试是平凡的，B 本来就是 0）")
    # B=0 时两条路径都等于 x @ W.T，测不出合并公式对不对。换一个非零的 B 再比一次。
    B_random = torch.randn_like(B) * 0.02
    y_lora = lora_forward(x, W, A, B_random)
    y_merged = x @ merge_weight(W, A, B_random).T
    print(f"B 非零时合并前后最大误差：{(y_lora - y_merged).abs().max().item():.3e}（应该也接近 0）")
    full, lora = params_full_vs_lora(768, 768, 16)
    print(f"单个 768x768 层：全参 {full:,}，LoRA(r=16) {lora:,}，占比 {lora / full:.2%}")

    print("\n== 练习 2：MiniMind 的 LoRA 挂在哪 ==")
    model = load_base()
    apply_lora(model)
    targets = lora_targets(model)
    print(f"挂了 LoRA 的层数：{len(targets)}")
    for name, in_f, out_f, rank in targets:
        print(f"  {name}: {in_f} -> {out_f}, rank={rank}")
    stats = lora_stats(model)
    print(f"总参数 {stats['total'] / 1e6:.3f}M，LoRA {stats['lora'] / 1e6:.3f}M，占比 {stats['ratio']:.2%}")
    for rank in (4, 8, 16, 32, 64):
        n = sum(params_full_vs_lora(in_f, out_f, rank)[1] for _, in_f, out_f, _ in targets)
        print(f"  rank={rank:2d}: LoRA 参数 {n / 1e6:.3f}M，占比 {n / stats['total']:.2%}")
    del model

    if not LORA_PATH.exists():
        print(f"\n[跳过练习 3、4] 还没有 {LORA_PATH}，等 LoRA 跑完拉回本地再运行")
        return

    print("\n== 练习 3：合并前后输出是否一致 ==")
    tok = AutoTokenizer.from_pretrained(str(TOKENIZER_PATH))
    prompt = "我最近经常头晕，可能是什么原因？"
    inputs = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                     add_generation_prompt=True, tokenize=False)
    input_ids = tok(inputs, return_tensors="pt", add_special_tokens=False)["input_ids"]

    model = load_base()
    with torch.no_grad():
        logits_base = model(input_ids).logits.clone()
    apply_lora(model)
    load_lora(model, str(LORA_PATH))
    with torch.no_grad():
        logits_lora = model(input_ids).logits.clone()
    n_merged = merge_into_model(model)
    with torch.no_grad():
        logits_merged = model(input_ids).logits
    print(f"合并了 {n_merged} 层")
    print(f"基模 vs 基模+LoRA 的最大 logits 差：{(logits_base - logits_lora).abs().max().item():.3e}（应该明显大于 0）")
    print(f"基模+LoRA vs 合并后的最大 logits 差：{(logits_lora - logits_merged).abs().max().item():.3e}（应该接近 0）")
    del model

    print("\n== 练习 4：基模 vs 基模+LoRA（医疗题 + 通用题） ==")
    prompts = [
        ("医疗", "我最近经常头晕，可能是什么原因？"),
        ("医疗", "颈椎病患者枕头多高比较好？"),
        ("通用", "用一句话解释什么是光合作用。"),
        ("通用", "1+1 等于几？"),
    ]
    base = load_base()
    lora_model = load_base()
    apply_lora(lora_model)
    load_lora(lora_model, str(LORA_PATH))
    for kind, p in prompts:
        print(f"\n[{kind}] 💬 {p}")
        print(f"  基模：{chat(base, tok, p)!r}")
        print(f"  +LoRA：{chat(lora_model, tok, p)!r}")


if __name__ == "__main__":
    main()
