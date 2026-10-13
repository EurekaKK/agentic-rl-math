"""基于 engine.Value 搭一个最小的神经网络库，并在 4 个样本上训练。

运行（在仓库根目录）：
    .venv/bin/python learn/day01_micrograd/nn.py
"""

import random

from engine import Value


class Module:
    """所有网络组件的基类，对应 PyTorch 的 nn.Module。"""

    def parameters(self):
        return []

    def zero_grad(self):
        # 梯度是用 += 累加的，所以每次反向传播前必须先清零，否则会混进上一步的梯度
        for p in self.parameters():
            p.grad = 0.0


class Neuron(Module):
    """一个神经元：out = tanh(w · x + b)。"""

    def __init__(self, nin, nonlin=True):
        # 权重随机初始化：如果全部初始化成同一个值，同一层的神经元算出的梯度完全一样，永远学不出差别
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(0.0)
        self.nonlin = nonlin

    def __call__(self, x):
        # sum 的初始值传 self.b，这样偏置也直接加进了计算图
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh() if self.nonlin else act

    def parameters(self):
        return self.w + [self.b]


class Layer(Module):
    """一层：nout 个互相独立的神经元，接收同一个输入。"""

    def __init__(self, nin, nout, **kwargs):
        self.neurons = [Neuron(nin, **kwargs) for _ in range(nout)]

    def __call__(self, x):
        out = [n(x) for n in self.neurons]
        return out[0] if len(out) == 1 else out

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]


class MLP(Module):
    """多层感知机：多个 Layer 串起来，上一层的输出就是下一层的输入。"""

    def __init__(self, nin, nouts):
        sizes = [nin] + nouts
        # 最后一层不加 tanh：输出层通常保持线性，由损失函数决定怎么解释输出
        self.layers = [
            Layer(sizes[i], sizes[i + 1], nonlin=(i != len(nouts) - 1)) for i in range(len(nouts))
        ]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]


# ----------------------------------------------------------------------
# 训练
# ----------------------------------------------------------------------

XS = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0],
]
YS = [1.0, -1.0, -1.0, 1.0]


def train(zero_grad=True, steps=300, lr=0.05, seed=42):
    random.seed(seed)  # 固定随机种子，保证两组对照实验的初始化完全相同
    model = MLP(3, [4, 4, 1])
    losses = []
    for _ in range(steps):
        # 1. 前向：算出每个样本的预测值
        preds = [model(x) for x in XS]
        # 2. 算 loss：均方误差，把所有样本的误差汇总成一个标量
        loss = sum((p - y) ** 2 for p, y in zip(preds, YS)) / len(XS)
        # 3. 梯度清零
        if zero_grad:
            model.zero_grad()
        # 4. 反向：算出 loss 对每个参数的梯度
        loss.backward()
        # 5. 更新：沿梯度的反方向走一小步，让 loss 变小
        for p in model.parameters():
            p.data -= lr * p.grad
        losses.append(loss.data)
    return model, losses


def main():
    model, losses = train(zero_grad=True)
    _, losses_bug = train(zero_grad=False)

    print(f"参数总数：{len(model.parameters())}\n")
    print(f"{'step':>5}  {'正常清零':>10}  {'忘了清零':>10}")
    for i in [0, 10, 50, 100, 150, 200, 250, 299]:
        print(f"{i:>5}  {losses[i]:>10.4f}  {losses_bug[i]:>10.4f}")

    print("\n训练后的预测（目标是 1, -1, -1, 1）：")
    print([round(model(x).data, 3) for x in XS])


if __name__ == "__main__":
    main()
