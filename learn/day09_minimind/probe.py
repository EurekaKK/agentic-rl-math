"""Day 9：拿 MiniMind 的模型代码做实验，验证读代码时得出的结论。

对照的代码：third_party/minimind/model/model_minimind.py（下面简称 mm）
对照的旧代码：learn/day05_llama/components.py（Day 5 你自己写的 RMSNorm、RoPE）

写完下面 5 个函数（把 raise NotImplementedError 换成你的实现），然后运行：
    .venv/bin/python learn/day09_minimind/probe.py

全部在 CPU 上跑，随机初始化的模型就够用，不需要训练好的权重。
"""

import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party" / "minimind"))
sys.path.insert(0, str(ROOT / "learn" / "day05_llama"))

import components as day05  # noqa: E402
from model.model_minimind import (  # noqa: E402
    MiniMindConfig,
    MiniMindForCausalLM,
    apply_rotary_pos_emb,
    precompute_freqs_cis,
    repeat_kv,
)


# ----------------------------------------------------------------------
# 练习 1：RoPE 和 Day 5 对上
# ----------------------------------------------------------------------


def rope_max_diff(head_dim: int = 96, seq_len: int = 64, base: float = 1e6) -> tuple[float, float]:
    """比较 Day 5 的 precompute_rope / apply_rope 和 MiniMind 的 precompute_freqs_cis / apply_rotary_pos_emb。

    返回 (cos 的最大绝对误差, 旋转后 q 的最大绝对误差)，两个 float。

    注意两边对 q 的形状约定不同：
    - Day 5 的 apply_rope 要的是 (B, H, T, head_dim)
    - MiniMind 的 apply_rotary_pos_emb 收到的是 (B, T, H, head_dim)，看它的 unsqueeze_dim 参数是怎么处理广播的
    随便造一个 q = torch.randn(2, seq_len, 8, head_dim)，分别喂给两边，再把形状对齐后比较。
    apply_rotary_pos_emb 要同时传 q 和 k，k 可以直接也传 q。
    """
    q = torch.randn(2, seq_len, 8, head_dim)
    cos1, sin1 = day05.precompute_rope(head_dim, seq_len, base)
    q1 = day05.apply_rope(q.transpose(1,2), cos1, sin1)
    q1 = q1.transpose(1,2)
    cos2, sin2 = precompute_freqs_cis(head_dim, seq_len, rope_base=base)
    q2, _ = apply_rotary_pos_emb(q, q, cos2, sin2)
    return (cos1 - cos2).abs().max().item(), (q1 - q2).abs().max().item()

# ----------------------------------------------------------------------
# 练习 2：GQA 的 repeat_kv
# ----------------------------------------------------------------------


def my_repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """x: (B, T, n_kv_heads, head_dim)，返回 (B, T, n_kv_heads * n_rep, head_dim)。

    用 torch.repeat_interleave 一行实现，结果要和 mm.repeat_kv 完全相等（torch.equal）。
    想一想：repeat_interleave 和 repeat 的区别是什么？用错了会让哪些 q 头配上错误的 kv 头？
    """
    if n_rep == 1:
        return x
    return torch.repeat_interleave(x, n_rep, dim=2)


# ----------------------------------------------------------------------
# 练习 3：KV Cache 占多少显存
# ----------------------------------------------------------------------


def kv_cache_bytes(
    num_layers: int, num_kv_heads: int, head_dim: int, seq_len: int, batch_size: int = 1, bytes_per_elem: int = 2
) -> int:
    """推理时 KV Cache 一共占多少字节（默认 bf16，每个数 2 字节）。

    提示：每一层、每个 token 都要存 k 和 v 两份，每份的形状是多少？
    注意 MiniMind 缓存的是 repeat_kv 之前还是之后的 k、v？（看 Attention.forward 里 past_kv 是在哪一行赋值的）
    """
    return num_layers * num_kv_heads * batch_size * seq_len * head_dim * bytes_per_elem * 2


# ----------------------------------------------------------------------
# 练习 4：KV Cache 的正确性
# ----------------------------------------------------------------------

@torch.no_grad
def kv_cache_max_diff(model: MiniMindForCausalLM, ids: torch.Tensor, prefill_len: int) -> float:
    """验证「带缓存的逐个 token 前向」和「整段一次前向」的 logits 一致。

    ids: (B, T) 的 token 编号。步骤：
    1. 整段前向一次：model(ids).logits，形状 (B, T, vocab)
    2. 先把前 prefill_len 个 token 一次喂进去（prefill），use_cache=True，拿到 past_key_values
    3. 再把剩下的 token **一个一个**喂进去，每次只传一个 token 和上一步的 past_key_values
    4. 每一步的输出 logits 和第 1 步里对应位置的 logits 比较

    返回所有步里的最大绝对误差（float）。用 torch.no_grad()。
    想一想：第 3 步里，模型怎么知道新 token 是第几个位置、该用哪个角度做 RoPE？（看 MiniMindModel.forward 的 start_pos）
    """
    ans = 0.0
    a = model(ids).logits # (B, T, vocab)
    past_key_values = model(ids[:, :prefill_len], use_cache=True).past_key_values
    for _ in range(prefill_len, ids.shape[1]):
        start_pos = past_key_values[0][0].shape[1]
        b = model(ids[:, start_pos:start_pos+1], past_key_values=past_key_values, use_cache=True)
        logits, past_key_values = b.logits, b.past_key_values
        ans = max(ans, (logits - a[:, start_pos:start_pos+1, :]).abs().max().item())
    return ans


# ----------------------------------------------------------------------
# 练习 5：KV Cache 省了多少时间
# ----------------------------------------------------------------------


def time_generate(model: MiniMindForCausalLM, ids: torch.Tensor, max_new_tokens: int, use_cache: bool) -> float:
    """调用 model.generate 生成 max_new_tokens 个 token，返回用时（秒）。

    要点：do_sample=False（贪心，结果可复现），eos_token_id=None（不提前停），
    use_cache 由参数决定。用 time.perf_counter() 计时。
    """
    start = time.perf_counter()
    model.generate(ids, max_new_tokens=max_new_tokens, use_cache=use_cache, do_sample=False, eos_token_id=None)
    end = time.perf_counter()
    return end - start

# ----------------------------------------------------------------------
# 检查
# ----------------------------------------------------------------------


def main() -> None:
    torch.manual_seed(0)

    cos_diff, q_diff = rope_max_diff()
    print(f"[1] RoPE: cos 误差 {cos_diff:.2e}，旋转后 q 误差 {q_diff:.2e}")
    assert cos_diff < 1e-5 and q_diff < 1e-4, "RoPE 没对上，检查形状约定"

    k = torch.randn(2, 10, 4, 96)
    assert torch.equal(my_repeat_kv(k, 2), repeat_kv(k, 2)), "repeat_kv 结果不同"
    print("[2] repeat_kv 一致")

    cfg = MiniMindConfig()
    mm_bytes = kv_cache_bytes(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim, seq_len=2048)
    qwen_bytes = kv_cache_bytes(28, 2, 128, seq_len=32768)
    qwen_mha_bytes = kv_cache_bytes(28, 12, 128, seq_len=32768)
    print(f"[3] MiniMind，2K 上下文：{mm_bytes / 2**20:.1f} MiB")
    print(f"    Qwen2.5-1.5B，32K 上下文：GQA {qwen_bytes / 2**30:.2f} GiB，如果是 MHA {qwen_mha_bytes / 2**30:.2f} GiB")
    assert mm_bytes == 2 * 8 * 2048 * 4 * 96 * 2, "MiniMind 的 KV Cache 大小不对"

    model = MiniMindForCausalLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 24))
    diff = kv_cache_max_diff(model, ids, prefill_len=16)
    print(f"[4] KV Cache 逐 token 前向 vs 整段前向：最大误差 {diff:.2e}")
    assert diff < 1e-4, "带缓存的结果和整段前向对不上"

    prompt = torch.randint(0, cfg.vocab_size, (1, 32))
    for n in (64, 256):
        t_cache = time_generate(model, prompt, n, use_cache=True)
        t_nocache = time_generate(model, prompt, n, use_cache=False)
        print(f"[5] 生成 {n} 个 token：有缓存 {t_cache:.2f}s，无缓存 {t_nocache:.2f}s，快 {t_nocache / t_cache:.1f} 倍")

    print("全部通过")


if __name__ == "__main__":
    main()
