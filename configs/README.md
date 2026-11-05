# configs

实验配置放在这里。每个文件都是**可直接运行**的启动脚本或 hydra 配置，路径用环境变量覆盖，
仓库里不写死云上路径。

| 文件 | 内容 | 对应 Day | 状态 |
|---|---|---|---|
| `grpo_reasoning_qwen3_1_7b.sh` | 纯推理 GRPO（baseline 2），GSM8K + MATH，2×48G | Day 24 | 冒烟待跑 |
| `grpo_tool_qwen3_1_7b.sh` | 带 Python 工具的 GRPO（主方法） | Day 29–31 | 未写 |
| `sft_lora_qwen3_1_7b.yaml` | 拒绝采样 + LoRA SFT（baseline 3） | Day 27 | 未写 |

## 约定

- 模型 ID、数据路径、输出目录都用环境变量（`MODEL` / `DATA_DIR` / `OUT_DIR`）覆盖；
- 每个实验固定随机种子、数据版本、git commit，结果表里能追溯；
- 正式训练前先跑 `STEPS=20` 的冒烟，确认显存、日志、reward、mask 都对；
- **不要写 shutdown**：实例按时长预付，关机不退钱；跑完把结果拉回本地即可（脚本见 `scripts/cloud/README.md`）。

## Day 24 的两次调用

```bash
# 1. 冒烟：只跑 20 步，看显存和日志
STEPS=20 bash configs/grpo_reasoning_qwen3_1_7b.sh 2>&1 | tee /root/logs/grpo_smoke.log

# 2. 正式：步数按实测 step time 自动算（16h 块里约 380 步）
bash scripts/cloud/session.sh
```

完整流程（setup → baselines → 冒烟 → 训练）、时间表和踩坑清单见 `scripts/cloud/README.md`。

## 预算倒推

```text
总步数 = 预算（元） / 每小时单价 / 每步秒数 × 3600
例：¥50 / ¥5.06/h / 90 s ≈ 395 步
```

超参来源见 `notes/day21.md`（GRPO 公式）、`notes/day22.md`（verl 的参数名和默认值）、
`notes/day23.md`（数据格式、reward、prompt 长度）。
