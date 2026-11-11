# configs

实验配置放在这里。每个文件都是**可直接运行**的启动脚本或 hydra 配置，路径用环境变量覆盖，
仓库里不写死云上路径。

| 文件 | 内容 | 对应 Day | 状态 |
|---|---|---|---|
| `grpo_reasoning_qwen3_1_7b.sh` | 纯推理 GRPO（baseline 2），GSM8K + MATH | Day 24 | ✅ 已跑（GSM8K 83.2%、MATH 62.6%） |
| `sft_lora_qwen3_1_7b.sh` | 拒绝采样数据 + LoRA SFT（baseline 3） | Day 27 | ✅ 已跑（79.3% / 59.0%） |
| `grpo_tool_qwen3_1_7b.sh` | 带 Python 工具的 GRPO（主方法） | Day 29–31 | 已写，待冒烟 |
| `tools/python_tool.yaml` | 工具声明（verl 的 `tool_config_path`） | Day 30 | 已写，待冒烟 |

## 约定

- 模型 ID、数据路径、输出目录都用环境变量（`MODEL` / `DATA_DIR` / `OUT_DIR`）覆盖；
- 每个实验固定随机种子、数据版本、git commit，结果表里能追溯；
- 正式训练前先跑 `STEPS=20` 的冒烟，确认显存、日志、reward、mask 都对；
- **不要写 shutdown**：实例按时长预付，关机不退钱；跑完把结果拉回本地即可（脚本见 `scripts/cloud/README.md`）；
- **工具 schema 和 prompt 只有一份来源**：`tools/python_tool.py:PYTHON_TOOL_SCHEMA` 同时被
  `agent/render.py`（baseline 1 的评测）和 `tools/python_tool.yaml`（训练）引用，
  `tests/test_tool_config.py` 会校验两边逐字一致。

## 三个实验怎么跑

### baseline 2：纯推理 GRPO（Day 24）

```bash
STEPS=20 bash configs/grpo_reasoning_qwen3_1_7b.sh   # 冒烟
STEPS=400 bash configs/grpo_reasoning_qwen3_1_7b.sh  # 正式
```

### baseline 3：LoRA SFT（Day 27）

```bash
# 1. 拒绝采样数据（GPU 上跑）：基座模型每题采 4 条，只留答对的
python scripts/build_sft_data.py --data /root/data/processed/gsm8k_train.parquet \
    --model /root/data/models/Qwen3-1.7B --n 4 --limit 2000 --out /root/results/sft_gsm8k_2000.jsonl

# 2. 转 verl SFT parquet（mssages 格式）
python scripts/build_sft_parquet.py --inputs /root/results/sft_gsm8k_2000.jsonl \
    --out /root/data/processed/sft_train.parquet

# 3. 训练（LoRA rank 32、2 epoch、45 分钟）
bash configs/sft_lora_qwen3_1_7b.sh
```

### 主方法：带工具的 GRPO（Day 31）

```bash
# 1. 工具版数据（extra_info 带 tools_kwargs、system prompt 换成工具版）
python scripts/build_tool_data.py --dataset all --out-dir /root/data/processed

# 2. 冒烟两步：重点看工具有没有被调用、工具 token 的 mask 是不是 0
STEPS=2 MASK_DEBUG=1 \
    DUMP_DIR=/root/results/rollout_dumps \
    bash configs/grpo_tool_qwen3_1_7b.sh 2>&1 | tee /root/logs/tool_smoke.log

# 3. 看 mask 结构（日志里的 [mask-debug]）和轨迹
python scripts/inspect_tool_rollout.py /root/results/rollout_dumps --show 3

# 4. 正式（MASK_DEBUG / DUMP_DIR 都不带，loop 回到 tool_agent）
STEPS=300 bash configs/grpo_tool_qwen3_1_7b.sh
```

工具脚本里已经 `export PYTHONPATH=/root/agentic_rl/src`——**`class_name` 要靠它才能 import**，
删掉会报 `ModuleNotFoundError: No module named 'agentic_rl'`。

## 预算倒推

```text
总步数 = 预算（元） / 每小时单价 / 每步秒数 × 3600
例：¥50 / ¥8/h / 130 s ≈ 1400 步（实际按显存和 KL 曲线再定）
```

超参来源见 `notes/day21.md`（GRPO 公式）、`notes/day22.md`（verl 参数名和默认值）、
`notes/day23.md`（数据格式、reward、prompt 长度）、`notes/day30.md`（工具版配置）。
