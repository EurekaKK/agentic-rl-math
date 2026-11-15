# 在 Colab 上跑（Day 31 起的备用算力）

> 来源：Google AI Ultra 每月送的 **1000 CU**（100 CU ≈ $9.99，1 CU ≈ ¥0.72）。
> 目标是「训练尽量搬过来、评测全部搬过来」，国内的按小时计费机器只留给交互式调试。

## 为什么是 Colab A100 80G

| | 智星云 1×4090 48G | Colab A100 80G |
|---|---|---|
| 显存 | 48 GB（要 39–41） | 80 GB（余量充足） |
| 内存 | 48 GB（估峰值 ~45，只剩 3G） | 83 GB（余 38G） |
| `TRAIN_BS` | 只能降到 16（和 baseline 2 口径不一致） | **保持 32，四组对比同口径** |
| 120 步耗时 | 11–12 h | **6–7 h** |
| 花费 | ¥62（吃掉全部余额） | **~50 CU**（1000 CU 的 5%） |

关键不是钱，是 **batch 能保持 32**：主方法和 baseline 2（纯推理 GRPO）必须同口径，
降到 16 会多一个解释不清的变量。

## CU 预算（1000 CU）

| 用途 | 预估 | 累计 |
|---|---|---|
| 环境 + 冒烟 × 3 次（第一次总会踩坑） | 45 CU | 45 |
| 工具 GRPO 120 步 | 50 CU | 95 |
| 合并 + 四组对比评测（8 次全量） | 15 CU | 110 |
| 消融训练 120 步（Day 34） | 50 CU | 160 |
| 消融评测 | 10 CU | 170 |
| 重跑缓冲（×3） | 150 CU | 320 |

**总计约 320 CU，余量 3 倍。** 真正卡人的不是 CU，是会话时长（12h/24h）。

## 第一次会话：只做「能不能跑」

目标 40 分钟、约 15 CU，**不追求训练效果**，只验证三件事：环境能装、vLLM 能起、
checkpoint 能存出来。

1. **本地打包**（一次就好）：

   ```bash
   bash scripts/colab/make_bundle.sh
   # → results/colab/agentic_rl.tgz（约 15MB：代码 + 4 个训练 parquet + 评测集）
   ```

   把 `agentic_rl.tgz` 传到 Drive 的 `agentic_rl/` 目录（浏览器拖拽即可）。

2. **Colab 里新建 notebook**，`代码执行程序 → 更改执行程序类型 → A100 GPU`，
   打开 `notebooks/colab_agentic_rl.ipynb`（本仓库自带），按顺序跑前 4 个 cell。

3. 第 2 个 cell 装完 torch **必须重启 runtime**（`代码执行程序 → 重启会话`）：
   Colab 的 kernel 可能在装之前就 import 过旧 torch，不重启会用到错版本。

4. 第 5 个 cell 跑冒烟：

   ```bash
   STEPS=2 SAVE_FREQ=1 bash scripts/colab/train_colab.sh
   ```

   判据：日志出现 2 次 `global_step_1` / `global_step_2`，且
   `ls /content/checkpoints/grpo_tool` 里能看到 `global_step_2`。

## 正式训练会话

```bash
STEPS=120 TRAIN_BS=32 SAVE_FREQ=25 bash scripts/colab/train_colab.sh
```

- 6–7 小时，适合开 **Pro+ 后台执行**（浏览器可以关）。
- 会话被回收也没关系：`SAVE_FREQ=25` + 后台每 5 分钟 rsync 到 Drive。
  重开会话后用 `trainer.resume_mode=auto`（配置里默认）继续。
- 跑完接着 `bash scripts/colab/finish_colab.sh` → 合并 HF 权重并同步到 Drive。

## 评测会话（最划算的部分）

L4 24G 就够，一次全量评测约 **1 CU**：

```bash
bash scripts/colab/eval_colab.sh zeroshot gsm8k     # baseline 0
bash scripts/colab/eval_colab.sh react gsm8k        # baseline 1（带工具）
bash scripts/colab/eval_colab.sh tool gsm8k global_step_120
```

结果落在 `/content/results/` 并同步到 Drive。

## Colab 特有的坑（都踩过或预判过）

| 坑 | 对策 |
|---|---|
| `/content` 不持久，重开就没 | 代码/数据都在 Drive 的 `agentic_rl.tgz`；结果 rsync 回 Drive |
| 装完 torch 版本不生效 | 装完**重启 runtime** 再继续 |
| 会话 12h / 后台执行 24h 上限 | `SAVE_FREQ=25` + 自动 rsync；断了重开续跑 |
| 空闲超时断开 | 训练用「后台执行」模式，不要挂在浏览器标签页上 |
| GPU 型号不保证 | 脚本开头打印 `nvidia-smi`；不是 80G 就换 runtime 再来 |
| Ray + multiprocessing 在 notebook 里偶发问题 | 训练脚本自己用 `bash` 起独立进程，不在 kernel 里跑 Ray |

## 和云主机版脚本的关系

`scripts/cloud/*` 是给「能 SSH 的按小时机器」用的（tmux + 看门狗 + 系统级安装），
`scripts/colab/*` 是它在 notebook 里的等价物，逻辑一致、安装方式不同：

| 事情 | cloud | colab |
|---|---|---|
| 装环境 | `setup.sh`（venv + cu130） | `setup_colab.sh`（系统 python + cu128/cu130 自动选） |
| 训练 | `train_tool.sh`（tmux） | `train_colab.sh`（前台 + 后台 rsync） |
| 收尾 | `finish_tool.sh`（等 tmux 结束） | `finish_colab.sh`（直接合并 + 同步） |
| 评测 | `baseline1.sh` / 各 eval 脚本 | `eval_colab.sh`（三种模式统一入口） |
