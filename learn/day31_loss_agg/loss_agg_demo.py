"""多轮 GRPO 的 loss 聚合：长度是怎么悄悄改变梯度的（Day 31 附加）。

两条轨迹，只有 assistant token 算 loss（mask=1）：
  A：短，100 个有效 token，advantage = +1
  B：长，400 个有效 token，advantage = -1

四种聚合方式（verl `agg_loss` 的命名）下，**每个 token 的系数**和**每条轨迹的总贡献**：

  token-mean             sum_t (A_i * loss_t) / N              N = 全 batch 有效 token 数
  seq-mean-token-mean    (1/B) * sum_i [ sum_t (...) / L_i ]   GRPO 原论文
  seq-mean-token-sum     (1/B) * sum_i sum_t (...)             每个序列等权，长度不归一
  seq-mean-token-sum-norm(1/B) * sum_i sum_t (...) / L_max      Dr. GRPO 的修法

关键差别只有一句话：**每个 token 的系数里有没有 1/L_i**。

- 有 1/L_i（seq-mean-token-mean）：短序列的每个 token 步长更大；Dr. GRPO 指出它
  「偏向短的正确答案和长的错误答案」——长错误答案每个 token 罚得轻，总罚不变，
  所以模型没有「说短点」的压力。
- 没有 1/L_i（token-mean / Dr. GRPO）：每个 token 步长一致，长序列总贡献 ∝ 长度。

多轮工具轨迹天然长短不一（多调一次工具、多写一段推理都变长），所以这个旋钮在
带工具的训练里比单轮更敏感。
"""

from __future__ import annotations

TRAJECTORIES = [
    {"name": "A 短", "tokens": 100, "advantage": 1.0},
    {"name": "B 长", "tokens": 400, "advantage": -1.0},
]


def token_mean_weight(trajectories):
    """每个 token 的系数是 1 / 全局有效 token 数。"""
    total = sum(item["tokens"] for item in trajectories)
    return [item["tokens"] / total for item in trajectories]


def per_token_coefficients(trajectories, mode: str, norm_len: int) -> list[float]:
    """每种聚合方式下，单个 token 的系数。"""
    batch = len(trajectories)
    total = sum(item["tokens"] for item in trajectories)
    if mode == "token-mean":
        return [1.0 / total for _ in trajectories]
    if mode == "seq-mean-token-mean":
        return [1.0 / (batch * item["tokens"]) for item in trajectories]
    if mode == "seq-mean-token-sum":
        return [1.0 / batch for _ in trajectories]
    if mode == "seq-mean-token-sum-norm":
        return [1.0 / (batch * norm_len) for _ in trajectories]
    raise ValueError(f"unknown mode: {mode}")


def main() -> int:
    total = sum(item["tokens"] for item in TRAJECTORIES)
    batch = len(TRAJECTORIES)
    modes = ["token-mean", "seq-mean-token-mean", "seq-mean-token-sum", "seq-mean-token-sum-norm"]
    norm_len = max(item["tokens"] for item in TRAJECTORIES)  # 固定预算，取 batch 内最长

    print(f"{'mode':<24}{'轨迹':<6}{'token':>6}{'每 token 系数':>14}{'该轨迹总贡献':>14}")
    contributions = {}
    for mode in modes:
        coeffs = per_token_coefficients(TRAJECTORIES, mode, norm_len)
        contributions[mode] = [c * item["tokens"] for c, item in zip(coeffs, TRAJECTORIES)]
        for item, coeff, contribution in zip(TRAJECTORIES, coeffs, contributions[mode]):
            print(f"{mode:<24}{item['name']:<6}{item['tokens']:>6}{coeff:>14.5f}{contribution:>14.3f}")

    # token-mean：长轨迹总贡献是短轨迹的 4 倍
    a = contributions["token-mean"]
    assert abs(a[1] / a[0] - 4.0) < 1e-9
    # GRPO 原式：两条轨迹总贡献相等，但短轨迹每个 token 的步长是长轨迹的 4 倍
    b = per_token_coefficients(TRAJECTORIES, "seq-mean-token-mean", norm_len)
    assert abs(b[0] / b[1] - 4.0) < 1e-9
    assert abs(contributions["seq-mean-token-mean"][0] - contributions["seq-mean-token-mean"][1]) < 1e-9
    # Dr. GRPO：每 token 系数固定，与序列长度无关
    d = per_token_coefficients(TRAJECTORIES, "seq-mean-token-sum-norm", norm_len)
    assert abs(d[0] - d[1]) < 1e-12

    print("\n解读：")
    print("- token-mean 把「多少 token」当成「多少话语权」：4 倍长 = 4 倍总贡献；")
    print("- GRPO 原式（seq-mean-token-mean）每条轨迹总贡献相等，但短轨迹每个 token 被放大了 4 倍，")
    print("  Dr. GRPO 指出这偏向「短的正确答案 + 长的错误答案」；")
    print("- 多轮工具轨迹天然长短不一（多调一次工具、多写一段推理都会变长），")
    print("  这个旋钮比单轮更敏感；")
    print("- 我们的配置是 loss_agg_mode=token-mean（verl 默认），和 baseline 2 纯推理 GRPO 一致，")
    print("  这样四组对比才没有额外变量；看曲线时要同时盯 response_length 和工具调用率。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
