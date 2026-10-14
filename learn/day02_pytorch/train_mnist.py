"""Day 2：用 PyTorch 训练 MNIST 手写数字分类器。目标：测试集准确率 ≥ 97%。

运行（在仓库根目录）：
    .venv/bin/python learn/day02_pytorch/train_mnist.py
"""

import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

DATA_DIR = Path(__file__).parent / "data"
BATCH_SIZE = 128
LR = 1e-3
EPOCHS = 3
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def get_loaders():
    # ToTensor：把 28×28、像素值 0–255 的图片转成形状 (1, 28, 28)、取值 0–1 的 float 张量
    # Normalize：减去均值、除以标准差（0.1307 和 0.3081 是 MNIST 训练集的统计值），
    #           让输入分布在 0 附近，训练更稳定
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    train_set = datasets.MNIST(DATA_DIR, train=True, download=True, transform=tf)
    test_set = datasets.MNIST(DATA_DIR, train=False, download=True, transform=tf)
    # DataLoader 负责把数据集切成一个个 batch。
    # 训练集 shuffle=True，每个 epoch 打乱一次顺序；测试集不需要打乱，batch 可以大一些
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=1000)
    return train_loader, test_loader


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO：两层全连接 784 → 256 → 10（用 nn.Linear）
        self.l1 = nn.Linear(784, 256)
        self.l2 = nn.Linear(256, 10)

    def forward(self, x: torch.Tensor):
        # x 的形状是 (B, 1, 28, 28)
        # 展平 → 第一层 → ReLU → 第二层 → 返回 logits，形状 (B, 10)
        # 最后不要加 softmax。为什么？（看看 F.cross_entropy 要求的输入是什么）
        x = x.flatten(start_dim=1) # (B, 784)
        x = self.l1(x) # (B, 256)
        x = torch.relu(x)
        x = self.l2(x) # (B, 10)
        return x


def train_one_epoch(model: nn.Module, loader, optimizer):
    # 1. 把模型切到训练模式
    model.train()
    # 2. 遍历 loader 得到 (x, y)，每个 batch：
    #    移到 DEVICE → 前向 → 用 F.cross_entropy 算 loss → 清零梯度 → 反向 → 更新参数
    #    （对照 Day 1 nn.py 的五步，这里清零和更新都交给 optimizer）
    sum_loss = 0.0
    batchs = len(loader)
    for x, y in loader:
        x = x.to(DEVICE)
        y = y.to(DEVICE)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        sum_loss += loss.item()
    # 3. 返回这个 epoch 所有 batch 的平均 loss（Python float）
    return sum_loss / batchs

@torch.no_grad()
def evaluate(model: nn.Module, loader):
    # 把模型切到评测模式，遍历 loader，统计预测正确的样本数，返回准确率（Python float）
    model.eval()
    correct_num = 0
    for x, y in loader:
        x = x.to(DEVICE)
        y = y.to(DEVICE)
        correct_num += (torch.argmax(model(x), dim=1) == y).sum().item()
    # 想一想：model.eval() 和 torch.no_grad() 分别管什么？为什么两个都要？
    return correct_num / len(loader.dataset)


def main():
    torch.manual_seed(0)
    train_loader, test_loader = get_loaders()
    model = MLP().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={DEVICE}，参数量={n_params:,}，每个 epoch {len(train_loader)} 个 step")

    # Adam 是对 Day 1 手写梯度下降的改进：每个参数有自己的自适应步长（Day 2 自测题会问）
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        t0 = time.time()
        loss = train_one_epoch(model, train_loader, optimizer)
        acc = evaluate(model, test_loader)
        print(f"epoch {epoch + 1}: train loss {loss:.4f}  test acc {acc:.2%}  ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
