"""确认服务器上的 llm 环境可以用 GPU。

运行：/home/zhangke/.local/bin/micromamba run -n llm python scripts/check_gpu.py
"""

import sys
import time
from pathlib import Path

import torch

print(f"Python {sys.version.split()[0]}，torch {torch.__version__}，CUDA（torch 自带）{torch.version.cuda}")
assert torch.cuda.is_available(), "torch.cuda.is_available() 为 False"
dev = torch.device("cuda")
props = torch.cuda.get_device_properties(dev)
print(f"GPU：{props.name}，显存 {props.total_memory / 2**30:.0f} GiB，算力 {props.major}.{props.minor}，bf16 {torch.cuda.is_bf16_supported()}")

# bf16 矩阵乘法的实测吞吐，A800 的标称峰值约 312 TFLOPS
n = 8192
a = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
b = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
for _ in range(3):
    a @ b
torch.cuda.synchronize()
iters = 20
t0 = time.perf_counter()
for _ in range(iters):
    a @ b
torch.cuda.synchronize()
dt = (time.perf_counter() - t0) / iters
print(f"bf16 矩阵乘法 {n}×{n}：{2 * n**3 / dt / 1e12:.0f} TFLOPS")

# 用 Day 6 手写的 Block 在 GPU 上跑一次前向和反向
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "learn" / "day06_scratch"))
from model import Block  # noqa: E402

block = Block(n_embd=1536, n_head=12, block_size=1024, dropout=0.0).to(dev)
x = torch.randn(8, 1024, 1536, device=dev, requires_grad=True)
with torch.autocast("cuda", dtype=torch.bfloat16):
    y = block(x)
y.float().pow(2).mean().backward()
torch.cuda.synchronize()
print(f"Day 6 Block（C=1536，12 头，T=1024）前向、反向正常，峰值显存 {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
print("环境检查通过 ✓")
