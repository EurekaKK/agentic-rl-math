"""Day 2 热身：PyTorch 基础。

把每个函数里的 raise NotImplementedError 换成你的实现，然后运行本文件自动检查：
    .venv/bin/python learn/day02_pytorch/basics.py
"""

import inspect
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------
# 练习 1：形状变换
# ----------------------------------------------------------------------


def flatten_images(x: torch.Tensor):
    """把一批图片展平成向量。

    x: (B, 1, 28, 28) → 返回 (B, 784)
    不要把 B 写死，batch 大小每次可能不同。查一下 view、reshape、flatten 这几个方法。
    """
    return x.flatten(start_dim=1) # 最优雅


# ----------------------------------------------------------------------
# 练习 2：线性层就是「矩阵乘法 + 广播」
# ----------------------------------------------------------------------


def linear(x: torch.Tensor, W: torch.Tensor, b: torch.Tensor):
    """x: (B, 784)，W: (784, 10)，b: (10,) → 返回 (B, 10)

    b 只有一维，怎么加到 (B, 10) 的每一行上？这就是广播（broadcasting）。
    """
    return x @ W + b


# ----------------------------------------------------------------------
# 练习 3：用 autograd 复现 Day 1 的神经元
# ----------------------------------------------------------------------


def neuron_grads():
    """o = tanh(x1*w1 + x2*w2 + b)，其中 x1=2, x2=0, w1=-3, w2=1, b=6.8813735870195432

    返回 (o 的值, w1 的梯度, x1 的梯度)，三个都是 Python float。
    哪些张量要设置 requires_grad=True？怎么把只有一个元素的张量转成 Python float？
    """
    x1 = torch.tensor(2, dtype=torch.float32, requires_grad=True)
    x2 = torch.tensor(0, dtype=torch.float32)
    w1 = torch.tensor(-3, dtype=torch.float32, requires_grad=True)
    w2 = torch.tensor(1, dtype=torch.float32)
    b = torch.tensor(6.8813735870195432, dtype=torch.float32)
    o = (x1 * w1 + x2 * w2 + b).tanh()
    o.backward()
    return o.item(), w1.grad.item(), x1.grad.item()

# ----------------------------------------------------------------------
# 练习 4：梯度累加
# ----------------------------------------------------------------------


def grad_after_two_backwards():
    """w = 3.0（需要梯度），loss = w ** 2。

    连续做两次「前向算 loss + backward」，中间不清零，返回 w.grad（Python float）。
    结果是多少？为什么？对应 Day 1 的哪个知识点？
    """
    w = torch.tensor(3.0, requires_grad=True)
    loss = w ** 2
    loss.backward()
    loss = w ** 2
    loss.backward()
    return w.grad.item()


# ----------------------------------------------------------------------
# 练习 5：推理时不记录计算图
# ----------------------------------------------------------------------


def predict_without_grad(model, x):
    """用 model 对 x 做前向并返回输出，但不要构建计算图（推理时不需要反向传播）。"""
    with torch.no_grad():
        return model(x)


# ----------------------------------------------------------------------
# 练习 6：手写交叉熵（LLM 训练用的就是它）
# ----------------------------------------------------------------------


def cross_entropy(logits: torch.Tensor, targets):
    """logits: (B, C) 未归一化的分数，targets: (B,) 每个样本正确类别的下标。

    返回所有样本的平均交叉熵（标量张量）。
    不许用 F.cross_entropy、F.log_softmax、F.softmax、torch.softmax、torch.logsumexp。

    提示：
    - 单个样本的交叉熵 = -log(softmax(z)[正确类别])
    - log(softmax(z)_i) = z_i - log(Σ_j exp(z_j))
    - 如果某个 logit 是 1000，exp(1000) 会怎样？有什么办法在不改变结果的前提下避免？
    - 取出每一行正确类别那一项：logits[torch.arange(B), targets]
    """
    c = torch.max(logits, dim=1, keepdim=True).values # (B,1)
    log_sum_e = c + torch.log(torch.sum((logits - c).exp(), dim=1, keepdim=True)) # (B,1)
    return (log_sum_e.squeeze(-1) - logits[torch.arange(logits.shape[0]), targets]).mean()


# ----------------------------------------------------------------------
# 练习 7：准确率
# ----------------------------------------------------------------------


def accuracy(logits: torch.Tensor, targets: torch.Tensor):
    """logits: (B, C)，targets: (B,)。返回预测正确的比例（Python float）。"""
    return (logits.argmax(dim=1) == targets).float().mean().item()


# ======================================================================
# 下面是检查代码，不用改
# ======================================================================


def _check_flatten():
    for B in (5, 3):
        x = torch.randn(B, 1, 28, 28)
        out = flatten_images(x)
        assert out.shape == (B, 784), f"B={B} 时形状是 {tuple(out.shape)}，应该是 ({B}, 784)"
        assert torch.equal(out[1], x[1].reshape(-1)), "形状对了，但元素顺序不对"


def _check_linear():
    x, W, b = torch.randn(4, 784), torch.randn(784, 10), torch.randn(10)
    out = linear(x, W, b)
    assert out.shape == (4, 10), f"形状是 {tuple(out.shape)}，应该是 (4, 10)"
    ref = torch.stack([x[i] @ W + b for i in range(4)])
    assert torch.allclose(out, ref, atol=1e-4), "数值不对"


def _check_neuron():
    o, gw1, gx1 = neuron_grads()
    for name, v in [("o", o), ("w1 的梯度", gw1), ("x1 的梯度", gx1)]:
        assert isinstance(v, float), f"{name} 应该是 Python float，实际是 {type(v).__name__}"
    assert math.isclose(o, 0.7071, abs_tol=1e-3), f"o = {o}，应该约等于 0.7071"
    assert math.isclose(gw1, 1.0, abs_tol=1e-3), f"w1 的梯度 = {gw1}，应该约等于 1.0"
    assert math.isclose(gx1, -1.5, abs_tol=1e-3), f"x1 的梯度 = {gx1}，应该约等于 -1.5"


def _check_two_backwards():
    g = grad_after_two_backwards()
    assert isinstance(g, float), f"应该返回 Python float，实际是 {type(g).__name__}"
    assert math.isclose(g, 12.0), f"返回 {g}，再想想：两次 backward 的梯度会怎样？"


def _check_no_grad():
    model = nn.Linear(4, 2)
    x = torch.randn(3, 4)
    out = predict_without_grad(model, x)
    assert torch.allclose(out, model(x)), "输出和 model(x) 不一致"
    assert not out.requires_grad, "输出还带着计算图（requires_grad=True）"


class _MaxNumel(torch.overrides.TorchFunctionMode):
    """记录这段代码里所有 torch 运算产生的最大张量有多少个元素。"""

    max_numel = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if isinstance(out, torch.Tensor):
            self.max_numel = max(self.max_numel, out.numel())
        return out


def _check_cross_entropy():
    # 只检查函数体：去掉 def 那一行和 docstring
    src = inspect.getsource(cross_entropy).split("\n", 1)[1].split('"""')[-1]
    for banned in ("cross_entropy(", "log_softmax", "softmax(", "logsumexp"):
        assert banned not in src, f"不许用 {banned.rstrip('(')}，请手写"
    logits, targets = torch.randn(8, 10), torch.randint(0, 10, (8,))
    out = cross_entropy(logits, targets)
    ref = F.cross_entropy(logits, targets)
    assert out.dim() == 0, f"应该返回标量，实际形状 {tuple(out.shape)}"
    assert torch.allclose(out, ref, atol=1e-5), f"结果 {out.item():.6f}，PyTorch {ref.item():.6f}"
    # 广播错误（比如 (B, 1) - (B,) 变成 (B, B)）求平均后数值可能碰巧是对的，
    # 所以额外检查计算过程中有没有出现比 logits 还大的中间张量
    logits, targets = torch.randn(64, 10), torch.randint(0, 10, (64,))
    with _MaxNumel() as m:
        cross_entropy(logits, targets)
    assert m.max_numel <= logits.numel(), (
        f"结果对了，但计算中出现了 {m.max_numel} 个元素的中间张量（logits 只有 {logits.numel()} 个），"
        "多半是广播把 (B,) 和 (B, 1) 变成了 (B, B)，检查每一步的形状"
    )
    big = torch.tensor([[1000.0, 0.0, -1000.0], [0.0, 1000.0, 999.0]])
    t = torch.tensor([0, 2])
    out = cross_entropy(big, t)
    ref = F.cross_entropy(big, t)
    assert torch.isfinite(out), f"logits 很大时结果是 {out.item()}，数值溢出了"
    assert torch.allclose(out, ref, atol=1e-4), f"logits 很大时结果 {out.item():.4f}，PyTorch {ref.item():.4f}"


def _check_accuracy():
    logits = torch.tensor([[2.0, 1.0], [0.0, 3.0], [5.0, 1.0], [1.0, 2.0]])
    targets = torch.tensor([0, 1, 1, 1])
    acc = accuracy(logits, targets)
    assert isinstance(acc, float), f"应该返回 Python float，实际是 {type(acc).__name__}"
    assert math.isclose(acc, 0.75), f"返回 {acc}，应该是 0.75"


CHECKS = [
    ("练习 1  形状变换", _check_flatten),
    ("练习 2  线性层与广播", _check_linear),
    ("练习 3  autograd 复现神经元", _check_neuron),
    ("练习 4  梯度累加", _check_two_backwards),
    ("练习 5  no_grad 推理", _check_no_grad),
    ("练习 6  手写交叉熵", _check_cross_entropy),
    ("练习 7  准确率", _check_accuracy),
]


def main():
    torch.manual_seed(0)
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
    main()
