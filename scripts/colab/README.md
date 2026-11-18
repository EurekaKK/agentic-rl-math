# 在 Colab 上跑（Day 31 起的备用算力）

> 来源：Google AI Ultra 每月送的 **1000 CU**（100 CU ≈ \$9.99，1 CU ≈ ¥0.72）。
> 目标是「训练尽量搬过来、评测全部搬过来」，国内的按小时计费机器只留给交互式调试。

## 为什么是 Colab A100（40G / 80G 均可）

| | 智星云 1×4090 48G | Colab A100（高内存模式） |
|---|---|---|
| 显存 | 48 GB（要 39–41） | 80 GB（余量充足）或 40 GB（自动开 `GPU_MEM=0.25` + `REF_OFFLOAD=true`） |
| 内存 | 48 GB（估峰值 ~45，只剩 3G） | **~83 GB（余量 ~40G，彻底避开主机内存 OOM）** |
| `TRAIN_BS` | 只能降到 16（和 baseline 2 口径不一致） | **保持 32，四组对比同口径** |
| 120 步耗时 | 11–12 h | **6–7 h** |
| 花费 | ¥62（吃掉全部余额） | **~50 CU**（1000 CU 的 5%） |

关键不是钱，是 **batch 能保持 32**：主方法和 baseline 2（纯推理 GRPO）必须同口径，
降到 16 会多一个解释不清的变量。

## 长时间稳定训练的防断连机制

之前用浏览器 Harness 跑 Colab 容易「跑着跑着自己结束」，根因是 `| tail` 吞输出与报错退出码、WebSocket 闪断触发 `SIGHUP`、以及 WebDriver 风控。现已全部改造：

1. **请用正常浏览器手动打开**（不要挂自动化 Chrome Harness，避开 WebDriver 风控）。
2. **`setsid` 脱离会话 + 重连自动附着**：`train_colab.sh` 把训练进程放进独立会话后台运行，PID 记录在 `/content/logs/train_<RUN>.pid`。哪怕网页闪断、刷新，后台训练也不会停；重连后再次运行同一个 Cell 会自动附着到存活的 PID 继续监控，不会重复起进程。
3. **30 秒轻量心跳 + 真实退出码透传**：去掉了所有 `| tail -N` 管道，每 30 秒打印一行时间、显存、内存与最新 step；若训练异常退出，当场打印最后 60 行报错并以非零退出码让 Cell 报红。
4. **按需同步 checkpoint + 结束自动合并 HF**：仅在 `latest_checkpointed_iteration.txt` 更新（完整写完一个 step）时才往 Drive 同步，且 Drive 上只保留最新 1 个 21GB FSDP 分片；训练正常结束时自动调用 `finish_colab.sh` 合并 3.4GB HF 权重存进 Drive。
5. **40GB / 80GB A100 自动适配**：脚本检测显存 `<60GB` 时自动切 `GPU_MEM=0.25` + `REF_OFFLOAD=true` + `GRAD_CKPT=true`，无需刷 80GB 机器。

## 操作步骤

1. **本地打包**（改过代码或脚本后跑一次）：

   ```bash
   bash scripts/colab/make_bundle.sh
   # → results/colab/agentic_rl.tgz（约 14MB：代码 + 4 个训练 parquet + 评测集）
   ```

   把 `results/colab/agentic_rl.tgz` 传到 Google Drive 的 `MyDrive/agentic_rl/` 目录，并把 `notebooks/colab_agentic_rl.ipynb` 上传到 Colab 打开。

2. **设置运行时**：`代码执行程序 → 更改执行程序类型 → A100 GPU`，并打开 **「高内存 (High-RAM)」**。

3. **按顺序执行 Notebook Cell**：
   - **Cell 1**：挂载 Google Drive。
   - **Cell 2**：解包 `agentic_rl.tgz` 并运行 `setup_colab.sh`（用 `uv` 建独立 Python 3.12 的 `/content/venv`，**无需重启会话**）。
   - **Cell 3**：检查 GPU 与 `/content/venv`。
   - **Cell 4**：跑 2 步冒烟（`RUN=grpo_tool_smoke MASK_DEBUG=1`），用 `inspect_tool_rollout.py` 验证工具调用与 `mask=0`。
   - **Cell 5**：跑 120 步正式训练（建议开启 `代码执行程序 → 后台执行会话`，跑完会自动合并 HF 权重到 Drive）。
   - **Cell 7**：切换到 **L4 GPU** 运行时，执行 `eval_colab.sh` 跑完 Baseline 1 与带工具 GRPO 的全量评测。
