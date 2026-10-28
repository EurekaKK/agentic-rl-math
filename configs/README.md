# configs

实验配置放在这里，Day 15 先留目录。计划：

| 文件 | 内容 | 对应 Day |
|---|---|---|
| `grpo_gsm8k_qwen3_1_7b.sh` | 纯推理 GRPO，GSM8K，单卡 A800 | Day 22–24 |
| `grpo_tool_gsm8k_qwen3_1_7b.sh` | 带 Python 工具的 GRPO | Day 29–31 |
| `sft_lora_qwen3_1_7b.yaml` | 拒绝采样 + LoRA SFT | Day 27 |

约定：

- 配置里的模型 ID、数据路径用环境变量覆盖，不在仓库里写死云上路径；
- 每个实验固定随机种子、数据版本、git commit，结果表里能追溯；
- 正式训练前先跑 `max_steps=5` 的冒烟测试，确认显存、日志、奖励和 mask。
