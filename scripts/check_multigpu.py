"""多卡环境检查：拓扑、NCCL 版本、all-reduce 带宽。

在云上 2 卡实例运行（Day 20）：

    torchrun --nproc_per_node=2 scripts/check_multigpu.py

它会做四件事：

1. 打印每张卡的型号、显存、算力；
2. rank 0 打印 ``nvidia-smi topo -m``，确认两张卡是 PCIe 还是 NVLink；
3. 跑 64MB / 256MB / 1GB 的 NCCL all-reduce，测实际带宽；
4. 打印 NCCL 相关环境变量，方便排查“卡住不动”的问题。

注意：这个脚本只验证通信，不验证 FSDP/vLLM。FSDP + TP 的完整冒烟测试在
Day 24 的 verl ``max_steps=5`` 里做。
"""

from __future__ import annotations

import os
import subprocess
import time

import torch
import torch.distributed as dist


def _print_rank0(message: str) -> None:
    if dist.get_rank() == 0:
        print(message, flush=True)


def main() -> None:
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])

    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")

    device = torch.device(f"cuda:{local_rank}")
    props = torch.cuda.get_device_properties(device)
    print(
        f"[rank {rank}] {props.name}, {props.total_memory / 2**30:.1f} GiB, "
        f"sm_{props.major}{props.minor}, torch {torch.__version__}, "
        f"CUDA {torch.version.cuda}, NCCL {torch.cuda.nccl.version()}",
        flush=True,
    )

    _print_rank0(f"world_size={world_size}")
    _print_rank0(
        "NCCL env: "
        + ", ".join(
            f"{key}={os.environ.get(key)}"
            for key in (
                "NCCL_DEBUG",
                "NCCL_IB_DISABLE",
                "NCCL_SOCKET_IFNAME",
                "NCCL_P2P_DISABLE",
            )
        )
    )

    if rank == 0:
        try:
            topo = subprocess.run(
                ["nvidia-smi", "topo", "-m"],
                check=False,
                capture_output=True,
                text=True,
            ).stdout
            print("nvidia-smi topo -m:\n" + topo, flush=True)
        except FileNotFoundError:
            print("没有找到 nvidia-smi，跳过拓扑检查", flush=True)

    # all-reduce 带宽：每个 rank 都拿同样大小的 tensor，测 10 次取平均。
    dist.barrier()
    for size_mb in (64, 256, 1024):
        n = size_mb * 1024 * 1024 // 4  # float32 = 4 bytes
        tensor = torch.ones(n, dtype=torch.float32, device=device)

        for _ in range(3):
            dist.all_reduce(tensor)
        torch.cuda.synchronize()
        dist.barrier()

        iters = 10
        start = time.perf_counter()
        for _ in range(iters):
            dist.all_reduce(tensor)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) / iters

        bytes_per_tensor = n * 4
        algo_gbps = bytes_per_tensor / elapsed / 1e9
        # nccl-tests 的 bus bandwidth：ring all-reduce 每个 rank 约搬 2*(N-1)/N 份数据
        bus_gbps = 2 * (world_size - 1) / world_size * bytes_per_tensor / elapsed / 1e9
        _print_rank0(
            f"all_reduce {size_mb:4d} MiB: {elapsed * 1e3:7.2f} ms, "
            f"algo {algo_gbps:6.1f} GB/s, bus {bus_gbps:6.1f} GB/s"
        )

    dist.barrier()
    dist.destroy_process_group()
    _print_rank0("多卡通信检查完成 ✓")


if __name__ == "__main__":
    main()
