# 大模型算法日常实习准备计划

## 目标

- **求职目标**：大模型方向算法日常实习，优先投 Agent 算法、大模型应用算法、业务线后训练（SFT/RL）岗位；不投基座预训练团队。
- **主项目**：Agentic RL——用 GRPO 训练一个 1.5B 左右的小模型，让它在解数学题时学会多轮调用 Python 工具，并和 prompt Agent、SFT、纯推理 RL 做对比。
- **节奏**：每天约 2 小时，每周 12–15 小时。Day 28 开始投递，Day 49 项目收尾，之后边面试边完善。
- **算力**：实验室 A800 80GB（`ssh THZ`），环境和目录约定见 [CLAUDE.md](CLAUDE.md)。

## 每天固定动作

- 在本文件中勾掉当天的任务，在 `notes/dayNN.md` 里记录当天学到的东西和遇到的问题（几行即可）。
- 从 Day 15 起，每周做 3–4 道 LeetCode Hot 100（每道约 30 分钟，可以放在周末）。

---

## 阶段 0：深度学习与 Transformer 基础（Day 1–7）

产出：脱稿手写一个 mini GPT。

- [x] **Day 1**：看 Karpathy「The spelled-out intro to neural networks and backpropagation: building micrograd」，跟着敲代码，搞懂计算图和反向传播。
- [x] **Day 2**：补 PyTorch 基础：tensor、autograd、`nn.Module`、优化器、训练循环；写一个 MNIST 分类器，跑通训练和测试。
- [x] **Day 3**：看「Let's build GPT: from scratch, in code, spelled out」前半部分：bigram 模型、数据批处理、self-attention 的矩阵推导（mask、softmax、缩放因子 √d）。
- [x] **Day 4**：看后半部分：多头注意力、FFN、残差连接、LayerNorm、Dropout；训出一个能生成文本的小 GPT。
- [x] **Day 5**：读 Datawhale happy-llm 的 Transformer 和 Decoder-only 章节；补 RoPE、RMSNorm、SwiGLU，以及 GPT 和 LLaMA 结构的差异。
- [x] **Day 5 补充（约 1 小时）**：彻底搞懂 RoPE 的数学。看一个 RoPE 讲解视频，然后完成 `learn/day05_llama/rope_lab.py`：二维旋转矩阵 → 复数视角 → 高维 RoPE 矩阵，并和 `apply_rope` 的高效实现对上；画「指针」图和远程衰减图。笔记写在 `notes/day05_rope.md`。
- [x] **Day 6**：**不看任何资料，从头手写** MHA、Transformer Block 和 causal mask，再和 Day 4 的代码对比。
- [x] **Day 7**：机动日，补没弄懂的部分。顺便在服务器上建好 `llm` 环境（步骤见 CLAUDE.md），确认 `torch.cuda.is_available()` 为 True。

## 阶段 1：用 MiniMind 走通大模型训练全流程（Day 8–14）

产出：搞懂预训练 → SFT → LoRA → DPO 每一步的数据格式、loss 和超参数。

- [x] **Day 8**：在服务器上 clone MiniMind，安装依赖，下载数据集；通读 README，画出整个训练流程。
- [x] **Day 9**：精读模型代码：RMSNorm、RoPE、GQA、SwiGLU FFN、KV Cache；对照 Day 5 的笔记。
- [x] **Day 10**：读预训练脚本（数据打包、next-token loss、学习率调度、梯度累积、bf16 混合精度），在 tmux 里启动预训练。
- [ ] **Day 11**：读 SFT 脚本（chat template、只对 assistant 部分算 loss 的 mask），跑 SFT，和预训练模型对比生成效果。
- [ ] **Day 12**：读 LoRA 实现（低秩分解、只训练 A/B 矩阵、合并权重），跑一次 LoRA，算出可训练参数占比。
- [ ] **Day 13**：读 DPO 实现（reference model、β、loss 推导思路），跑 DPO，观察 chosen 和 rejected 的 reward 变化。
- [ ] **Day 14**：总结一页笔记：预训练、SFT、RLHF 的区别；LoRA 原理；DPO 和 PPO 的区别。这些都是面试高频题。

## 阶段 2：Baseline 与纯推理 GRPO（Day 15–28）

产出：第一组实验数据，并写好简历初稿。**Day 28 开始投递。**

- [ ] **Day 15**：搭建项目代码结构（见 CLAUDE.md）；选定基座模型，默认 `Qwen2.5-1.5B-Instruct`，当天确认是否有更新的同尺寸版本；通过 hf-mirror 下载。
- [ ] **Day 16**：用 vLLM 写评测脚本：GSM8K test 和 MATH-500，包括答案抽取和准确率计算。测出 zero-shot CoT 的 baseline。
- [ ] **Day 17**：实现 Python 沙箱工具（子进程执行、超时和资源限制），写一个 ReAct prompt Agent，测准确率和平均工具调用次数。这是 **baseline 1**。
- [ ] **Day 18**：读 DeepSeekMath 论文中的 GRPO 部分和 TRL `GRPOTrainer` 文档；手推组内 advantage 和 KL 项，写清楚 PPO、GRPO、DPO 三者的区别。
- [ ] **Day 19**：写奖励函数（答案正确性 + 格式），并写单元测试覆盖边界情况，比如答案格式不对、有多个答案。
- [ ] **Day 20**：GRPO 冒烟测试：少量训练步，调通显存（vLLM colocate、gradient checkpointing）和日志（TensorBoard）。
- [ ] **Day 21–22**：正式跑纯推理 GRPO（不带工具）；监控 reward、回答长度、KL 和熵。
- [ ] **Day 23**：评测各个 checkpoint，填写结果表。这是 **baseline 2：纯推理 RL**。
- [ ] **Day 24**：SFT 对照组：用拒绝采样收集答对的推理轨迹，做 LoRA SFT 并评测。这是 **baseline 3：SFT**。
- [ ] **Day 25**：做一个消融实验，从组大小 G、KL 系数、去掉格式奖励中选一个。
- [ ] **Day 26**：把结果表和训练曲线写进 README；写简历项目描述（STAR 格式，带具体数字，标注「进行中」）。
- [ ] **Day 27**：八股复习：Attention 和复杂度、RoPE、KV Cache、MQA/GQA、LoRA、量化、PPO/DPO/GRPO。自己准备「项目被深挖」的 20 个问题和回答。
- [ ] **Day 28**：**里程碑：开始投递。** 投牛客、BOSS 和各公司官网，每天保持投递。

## 阶段 3：Agentic RL——多轮工具调用（Day 29–42）

产出：核心结果，即带工具的 RL 和三个 baseline 的对比，以及至少两组消融实验。

- [ ] **Day 29**：新建 `llm-verl` 环境（按 verl 文档的版本矩阵安装，和 `llm` 环境分开）；跑通 verl 官方 GSM8K GRPO 示例。
- [ ] **Day 30**：读 verl 多轮 rollout 和工具调用的文档；跑通官方的多轮工具调用 GSM8K 示例。
- [ ] **Day 31**：把 Day 17 的 Python 沙箱接入 verl 的工具接口：工具 schema、返回结果格式、超时和报错处理。
- [ ] **Day 32**：数据预处理：GSM8K train 加 MATH 训练集的子集，转成 verl 的 parquet 格式；写 system prompt 和工具说明；奖励函数复用 Day 19 的实现。
- [ ] **Day 33**：冒烟测试：人工检查 rollout 轨迹，**确认工具返回的 token 没有参与 loss 计算**（mask 正确）。
- [ ] **Day 34–36**：正式训练；监控 reward、工具调用率、调用成功率、平均轮数和回答长度。
- [ ] **Day 37**：评测，完成四组对比：prompt Agent、SFT、纯推理 RL、带工具 RL。
- [ ] **Day 38–39**：消融 1：奖励塑形——加不加「调用工具奖励」，观察是否出现 reward hacking（比如为了拿奖励无意义地调用工具）。
- [ ] **Day 40**：消融 2：最大轮数限制，或者 1.5B 和 3B 模型对比（3B 用 LoRA）。
- [ ] **Day 41**：案例分析：挑出好轨迹和坏轨迹，归类失败模式（过度调用工具、代码报错后不会修正、提前给出答案等）。
- [ ] **Day 42**：更新 README（结果表、曲线、案例）和简历，把「进行中」改成最终数字。

## 阶段 4：收尾与面试强化（Day 43–49）

- [ ] **Day 43–45**：（选做）扩展到检索工具：参考 Search-R1，在 HotpotQA 上用本地 BM25 检索一个小规模 Wikipedia 子集。时间不够就跳过。
- [ ] **Day 46**：整理 GitHub 仓库：README、一键复现脚本、实验配置。
- [ ] **Day 47**：模拟面试：限时 10 分钟讲清楚项目，再回答自己准备的深挖问题。
- [ ] **Day 48**：复习八股，并对照收到的面试反馈查漏补缺。
- [ ] **Day 49**：复盘这七周，决定后续方向（继续加深项目，还是专注面试）。

---

## 进度落后时的取舍

- **落后 3 天以内**：压缩 Day 7 和 Day 14 两个机动日。
- **阶段 1 卡住**：MiniMind 的预训练可以只读代码、不跑完，SFT、LoRA、DPO 必须跑。
- **阶段 2 卡住**：Day 24 的 SFT 对照组和 Day 25 的消融可以推迟到阶段 3 之后再做，**不要推迟 Day 28 的投递**。
- **阶段 3 卡住**：verl 多轮调用调不通的话，可以改用 TRL 加自己写的多轮 rollout，或者先只做单轮工具调用。
- **阶段 4**：Day 43–45 的检索扩展随时可以放弃。

## 结果记录

| 方法 | GSM8K | MATH-500 | 平均工具调用次数 | 备注 |
|---|---|---|---|---|
| Zero-shot CoT | | | – | |
| Prompt ReAct Agent | | | | baseline 1 |
| 纯推理 GRPO | | | – | baseline 2 |
| LoRA SFT | | | | baseline 3 |
| 带工具 GRPO | | | | 主方法 |
