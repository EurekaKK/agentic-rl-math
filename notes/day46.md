# Day 46：从 Colab 搬到 AutoDL（vGPU 48G）——无卡模式准备 + 三个环境坑

日期：2026-12-04。机器：**AutoDL vGPU-48GB**（实为 RTX 4090 48G 改版，754 GB 内存、200 GB 数据盘、
驱动 595.71.05 / CUDA 13.2），**¥2.88/时**。

## 0. 一句话

Colab 停用后改用按小时计费的 AutoDL。**把「装环境/下数据」全部放在无卡模式（¥0.1/时）做，
GPU 只用来跑训练**——这一步本身花了 ¥0.1，替代了昨晚在 GPU 上失败的 ¥26。

## 1. 昨晚（12-03 夜）为什么白烧 ¥26

| 时间 | 事件 |
|---|---|
| 23:43 | 开始装环境（pip 装 torch 依赖，串行下载 67 个包，27 分钟没装完） |
| 00:38 | 换 uv 并行，8.3 GB 依赖很快下完 |
| 00:57 | 装完，但自检其实没过（当时没拦住） |
| 02:26 | 训练链等环境 90 分钟无果，自行退出 |
| 01:22 | **本地夜间守卫进程无声消失**（之后无人关机） |
| 08:40 | 我 SSH 上去测 `import verl`，进程崩、连接被远端断开 |
| 09:00 | 控制台显示已关机（机器已停机，但此前空转约 7 小时） |

**守卫为什么死的：到现在没有明确结论**，能排除的都排除了：

| 假设 | 证据 |
|---|---|
| Mac 睡眠 | `pmset: sleep 0 (sleep prevented by powerd)`，01:00–02:00 无任何 Sleep 事件 ❌ |
| Mac 重启 | `uptime: up 4 days 12h`，上次重启 11-29 ❌ |
| 内存压力被杀 | runningboardd 日志里没有该进程，无 jetsam 记录 ❌ |
| 崩溃 | `~/Library/Logs/DiagnosticReports` 无对应报告（SIGKILL 也不产生） ❌ |
| Orca 重启 | Orca 进程 PID 从 22:30 未变 ❌ |
| 自身报错退出 | 脚本每条退出路径都先写日志，日志停在正常状态行 ❌ |

对照实验：用同样的 `launch_detached`（`os.setsid`）起的探针进程，**ppid 变成 1、sess=0、持续存活**，
说明「脱离会话」本身是有效的。所以结论只能是：**某个外部力量把它 SIGKILL 了**，具体是谁没查出来。

⇒ **工程结论（比根因更重要）：不要把「到点关机」押在本地进程上。** 改用 **AutoDL 控制台的
「设置定时关机」**（平台侧，跟本机状态无关），本地脚本只做「尽力而为」。

## 2. 今晚（12-04）：无卡模式准备，全部成功

在无卡模式（CPU，¥0.1/时）里做完这些，切 GPU 后数据盘 `/root/autodl-tmp` 全部保留：

| 步骤 | 结果 |
|---|---|
| venv（conda python 3.12 + `--system-site-packages`） | ✅ |
| torch 2.11.0+cu130（本地 wheel 531 MB，`--no-deps`） | ✅ |
| **torchvision 0.26.0+cu130**（关键，见坑 2） | ✅ |
| vllm 0.24.0（`--no-deps`）+ 67 个依赖（uv 并行） | ✅ |
| verl 0.9.1（codeload tarball）+ ray/hydra/tensordict 等 | ✅ |
| E8 / C 权重（各 3.3 GB，rsync 断点续传） | ✅ |
| `gsm8k_train_tool` / `math_train_tool` / **`mix_train_tool`（21309 条，musttool 30%）** | ✅ |
| 自检：`torch / torchvision / vllm / transformers / verl.trainer.main_ppo / agentic_rl` | ✅ 全部 OK |

## 3. 三个坑（都写进脚本了）

### 坑 1：uv 会把 torch 升级掉，vllm 的 ABI 就不认

```
我们钉的：torch 2.11.0+cu130
uv 装的：torch 2.15.0+cu132      ← 依赖解析选了最新
vllm 0.24 的二进制是对着 2.11.0 编译的 → import 直接崩
```

修法：所有依赖装完后**最后一步**用 `pip install --no-deps --force-reinstall <本地 torch wheel>`
钉回去，再逐个 `import` 验证。`scripts/cloud/prep_cpu.sh` 已经这么做。

### 坑 2：torchvision 必须和 torch 配对（昨晚崩溃的真凶）

`--system-site-packages` 让 venv 继承了 conda 里为 **torch 2.15** 编的 **torchvision 0.27.1**，于是：

```
RuntimeError: operator torchvision::nms does not exist
  ↑ transformers.image_utils → torchvision.transforms → 崩
```

版本对应关系（查 PyPI 元数据确认）：`torch 2.11 ↔ torchvision 0.26.0`、`0.27 ↔ torch 2.12`。
阿里云 `pytorch-wheels/cu130/` 目录里**没有 0.26**，要从 `download.pytorch.org/whl/cu130/` 取
（该域名在这个容器里可达）。

### 坑 3：rsync 排除数据目录要锚定

```bash
rsync --exclude data ...     # ❌ 会连 src/agentic_rl/data 一起排除
                             #    → ModuleNotFoundError: agentic_rl.data
rsync --exclude=/data ...    # ✅ 只排除仓库根目录的 data/
```

`.gitignore` 里已经为同一个坑写过注释（「不要用 `data/`，会连 `src/agentic_rl/data` 一起忽略」），
上云时又踩了一次。

### 附带：SSH 公钥用错

本机 `~/.ssh/config` 给 `*.seetacloud.com` 指定了 `id_ed25519_autodl`，而服务器授权的是 `id_ed25519`：

```bash
ssh -i ~/.ssh/id_ed25519 -o IdentitiesOnly=yes -p 38754 root@connect.westb.seetacloud.com
```

## 4. 当前状态与下一步

| 项 | 状态 |
|---|---|
| 环境（无卡模式准备好，数据盘保留） | ✅ 可切 GPU 直接训练 |
| **E-cost（δ=0.3，20 步）** | ⏸ **待跑**（代码 `e9c1426` 已就绪，数据与环境已就绪） |
| C 的 MATH-500 补格 | ⏸ 待跑（15 分钟） |
| 纯推理 GRPO / LoRA SFT 的 2048 口径重测 | ⏸ 待定（80G 卡 18h ≈ ¥144） |

**下一步（切 GPU 模式后）**：
1. 控制台「设置定时关机 = 2 小时」（平台侧兜底）
2. `nvidia-smi` + `torch.cuda.is_available()` 自检
3. `tmux new -d -s auto 'ROOT=/root/autodl-tmp bash scripts/cloud/auto_ecost.sh > .../auto_runner.log 2>&1'`
4. 跑完拉结果 → 手动关机（不再依赖本地守护进程）

## 5. 成本账

| 项 | 花费 |
|---|---|
| 12-03 夜（空转 ~7 小时 + 装环境） | **约 ¥26**（浪费） |
| 12-04 无卡模式准备（~1 小时） | 约 ¥0.1 |
| Colab（累计 168 CU，已停用） | — |
| E-cost 一次成功的预计成本 | 训练 1 h + 评测 0.5 h ≈ **¥4.3** |
