# 大模型算法岗准备计划

## 目标

- **求职目标**：2027 届春招（预计 2027 年 2–4 月），大模型算法岗，优先 Agent 算法、后训练（SFT/RL）、大模型应用算法。目标是简历上有一个能被深挖的 Agentic RL 项目，拿到算法岗的面试机会。
- **主项目**：Agentic RL——用 GRPO 训练一个 1.7B 的 Qwen3 模型，让它在解数学题时学会多轮调用 Python 工具，并和 prompt Agent、SFT、纯推理 RL 做对比。
- **节奏**（2026-10-27 起调整）：在外实习期间，工作日每天约 1 小时，周末每天 2–3 小时。每个「Day」是一次约 1 小时的任务；标 **[周末]** 的需要整块时间，一般是开云 GPU、启动或检查训练。
- **算力**：租云 GPU，按小时计费。Day 15 选定 **2×4090 48G 同机实例**（智星云 ¥2.53/卡时，共绩 ¥3.02/卡时）；单卡 A100/A800 80G（¥8.0–8.2/时）作备选；**实例内存至少 16 vCPU / 64GB**。AutoDL 2026-10 全无货。只在训练和评测时开机，跑完自动关机；代码、单元测试、数据处理都在本地 Mac 上做。阶段 0–1 用的实验室 A800 已经不能用了。
- **预算**：整个项目目标墙钟 50 小时 = 100 卡时，按 ¥2.20–3.02 估算 **¥240–330**（含存储），上限 ¥450。Day 24 冒烟测试后用实际每步耗时和多卡扩展效率重算。
- **框架**：阶段 2、3 都用 verl。纯推理 GRPO 和带工具 GRPO 用同一套框架、同一组超参，对比更公平，也只需要学一个框架、建一个环境。
- **里程碑**：12 月底主结果（四组对比）出齐；1 月做消融、案例分析、README、简历和面试准备；2 月开始春招投递。

## 每天固定动作

- 在本文件中勾掉当天的任务，在 `notes/dayNN.md` 里记几行当天学到的东西和遇到的问题。
- 周末做 1–2 道 LeetCode Hot 100，可以放在等训练的时候做（春招算法岗有笔试）。
- 云 GPU 开机前先想好要跑什么，用完立刻关机。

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
- [x] **Day 7**：机动日，补没弄懂的部分。顺便在服务器上建好 `llm` 环境（步骤见 AGENTS.md），确认 `torch.cuda.is_available()` 为 True。

## 阶段 1：用 MiniMind 走通大模型训练全流程（Day 8–14）

产出：搞懂预训练 → SFT → LoRA → DPO 每一步的数据格式、loss 和超参数。

- [x] **Day 8**：在服务器上 clone MiniMind，安装依赖，下载数据集；通读 README，画出整个训练流程。
- [x] **Day 9**：精读模型代码：RMSNorm、RoPE、GQA、SwiGLU FFN、KV Cache；对照 Day 5 的笔记。
- [x] **Day 10**：读预训练脚本（数据打包、next-token loss、学习率调度、梯度累积、bf16 混合精度），在 tmux 里启动预训练。
- [x] **Day 11**：读 SFT 脚本（chat template、只对 assistant 部分算 loss 的 mask），跑 SFT，和预训练模型对比生成效果。
- [x] **Day 12**：读 LoRA 实现（低秩分解、只训练 A/B 矩阵、合并权重），跑一次 LoRA，算出可训练参数占比。
- [x] **Day 13**：读 DPO 实现（reference model、β、loss 推导思路），跑 DPO，观察 chosen 和 rejected 的 reward 变化。
- [x] **Day 14**：总结一页笔记：预训练、SFT、RLHF 的区别；LoRA 原理；DPO 和 PPO 的区别。这些都是面试高频题。

## 阶段 2：工具链与 baseline（Day 15–27）

产出：判分、评测、沙箱都在本地写好并有单元测试；三个 baseline 的数字。

- [x] **Day 15**：搭项目代码结构；选定基座模型 **Qwen3-1.7B**（主实验非思考模式）；云平台改为 **2×48G 同机实例**（智星云 2×4090 ¥2.53/卡时主用、共绩 ¥3.02/卡时备用；A6000/A40 48G 更稳；AutoDL 全无货），训练 FSDP=2 + rollout vLLM TP=2；预算约 ¥240–330，上限 ¥450；实机检查：A100 80G 可用（bf16 241.9 TFLOPS），但 15GB 内存不够 GRPO，Day 20 需 64GB；笔记见 `notes/day15.md`。
- [x] **Day 16**：答案抽取和判分模块：GSM8K 的数值答案、MATH 的 `\boxed{}`、数值和表达式等价；单元测试覆盖边界情况，比如格式不对、有多个答案。这就是后面奖励函数的核心。笔记见 `notes/day16.md`。
- [x] **Day 17**：评测脚本：`eval/datasets.py` 读 jsonl/parquet、`eval/generate.py`（vLLM，`n>1` 一次采样多条）、`eval/run.py` 边跑边写明细、`scripts/eval_zeroshot.py`；本地用 6 条现成回答跑通判分和统计（33.3%，含歧义、空回答、截断各 1 条）；生成结果带 `finish_reason`，截断单独统计。评测集定为 **MATH-500**（500 条，和文献可比），训练用 GSM8K train + MATH-lighteval train。笔记见 `notes/day17.md`。
- [x] **Day 18**：Python 沙箱工具：子进程执行（独立会话，超时 `killpg` 连孙进程一起清）、`RLIMIT_CPU/AS/FSIZE`、输出落盘 + 保留头尾截断、临时目录和环境变量清洗；三个预算收进 `config.py`（5s / 1024MB / 1200 字符）。内存上限只在 Linux 生效：macOS 实测 `setrlimit(RLIMIT_AS/DATA)` 直接 EINVAL，同一进程里 `NOFILE/NPROC/FSIZE/CPU/STACK` 都能改。12 个测试。笔记见 `notes/day18.md`。
- [x] **Day 19**：ReAct prompt Agent 循环：`agent/parse.py`（`<tool_call>` JSON + 代码块兜底）、`agent/react.py`（`chat`/`execute` 注入、observation 用 `user` 角色、轮数用完算错）、`prompts.py` 定工具接口；本地 Qwen2.5-0.5B-Instruct + MPS 跑 3 道 GSM8K（33.3%，1/3 题调用工具）。关键发现：0.5B 不会主动发起 JSON 工具调用（zero-shot 和 one-shot 都 0/2），但会写 ```python 代码块、也能正确使用 observation；算错是因为计划本身错（漏了早餐吃掉的 3 个蛋）——**工具不修正错误计划**。baseline 1 要在 Day 20 换 Qwen3-1.7B 重测。14 个新测试。笔记见 `notes/day19.md`。
- [x] **Day 20 [周末]**：云端 baseline：A100 80G 上跑 zero-shot CoT（baseline 0）和 ReAct prompt Agent（baseline 1）。**结果**：GSM8K test 全量 1319 题 CoT **78.2%**（truncated 5）；MATH-500 CoT **58.2%**（truncated 123）；ReAct 先 20 题验证 tool_calls **1.05**（`tools=` 渲染修复生效），全量 **56.0%**、平均工具调用 0.81、平均 1.80 轮。**关键发现：prompt Agent 比 zero-shot CoT 低 22 个点**——1.7B 上工具反而拖后腿，这正是 RL 要解决的问题。笔记见 `notes/day24.md`。
- [x] **Day 21**：读 DeepSeekMath 4.1（公式 1–4），推清组内 advantage `(r−mean)/std`、baseline 为什么与动作无关即可无偏、无梯度组（std=0）、KL 进 loss 与进 reward 的梯度区别、k1 与 k3（k3 恒非负，`low_var_kl`）。练习代码 `learn/day21_grpo/grpo_math.py`（四个函数）+ 6 个性质测试；踩坑：`Sequence` 不能做减法、`math.isclose(std, 0)` 判不了极小的 std。笔记见 `notes/day21.md`。
- [x] **Day 22**：读 verl v0.9.1 的 GSM8K GRPO 示例：数据 parquet 的 5 个字段（`extra_info.index` 是同题分组的 key）、reward 只落在最后一个 token（`naive.py:153`）、`compute_grpo_outcome_advantage`（`core_algos.py:267`，含 epsilon 与 G=1 特判）、超参（n=5 / train_batch 512 prompt / mini_batch 256 prompt×n / kl_loss_coef 0.001 / loss_agg_mode=token-mean）。顺带搞清 Dr. GRPO 的两个偏差：长度偏差（序列内除以 |o_i|，verl 默认已修）和难度偏差（二值 reward 下 std∈[0.33,0.5]，最多 1.5 倍）。笔记见 `notes/day22.md`。
- [x] **Day 23**：数据预处理 + verl reward：`data/math_datasets.py` 把 GSM8K train（7473 条）和 MATH-lighteval train（7436 条，solution 里抽不出 boxed 的 64 条丢掉）转成 verl parquet，`extra_info.index` 连续唯一；`rewards/verl_reward.py` 接 Day 16 判分，`score = 1.0×答对 + 0.1×格式`，歧义直接 0，返回 dict 记 acc/format；格式分只看合法 `\boxed{}`。踩坑：MATH-lighteval 没有 answer 字段、`datasets` 库访问镜像 API 不通（改成直接下载 parquet）。12 个新测试。笔记见 `notes/day23.md`。
- [x] **Day 24 [周末]**：纯推理 GRPO 上机。24h A100 块，400 步（约 130 s/步，14h03m），n=8、batch 32、lr 1e-6、kl_coef 0.001。**结果**：GSM8K 全量 **78.2% → 82.5%（+4.3）**，MATH-500 **58.2% → 62.2%（+4.0）**；step150 在 200 题子集最高（83.5%）但全量不如 step400，说明小样本评测不可靠。训练 reward 全程走平（0.30→0.32）但 greedy 评测涨 4 点——训练用 T=1.0 采样，reward 不是好指标。踩了 9 个环境坑（见 `notes/day24.md`），其中 ref logprob 靠 dynamic batching 从 317s 降到 19s。收尾产出拒绝采样数据 1429 条（800 题 × 4）。
- [x] **Day 25**：训练曲线与 checkpoint 评测。曲线脚本 `scripts/plot_training.py`（日志 → 6 张图 + 前后对比）。**发现**：训练 reward 走平（0.30→0.32）但 greedy 评测涨 4 点；熵 0.165→0.045 塌缩、KL 0.0009→0.058 上升；200 题子集与全量结论相反（子集说 step150 最好、全量说 step400 最好）→ **报数只用全量**。**续跑实验**：从 step400 再跑 100 步、`kl_coef` 0.01 + T=0.7，GSM8K **83.2%**、MATH **62.6%**，熵回升到 0.045——`kl_coef=0.01` 能托住探索，训练 reward 也终于和评测口径一致。笔记见 `notes/day25.md`。
- [x] **Day 26**：拒绝采样脚本 `scripts/build_sft_data.py` + `data/sft.py`（答对、不截断、同题去重、每题上限）。用基座模型采样：GSM8K 2000 题 × 4 → 3598 条，MATH 1500 题 × 4 → 2630 条，合计 6228 条。踩坑：`parse_expr('1, 2')` 返回 sympy Tuple 导致判分崩，已修并加回归测试。
- [x] **Day 27 [周末]**：LoRA SFT（baseline 3）。`configs/sft_lora_qwen3_1_7b.sh`，rank 32/alpha 64、lr 1e-4、2 epoch（380 步）、batch 32，45 分钟跑完（6.9 s/步，显存 13.7 GB）。**结果：GSM8K 78.2% → 79.3%（+1.1）、MATH 58.2% → 59.0%（+0.8）**，远低于 GRPO 的 +5.0/+4.4。原因：T=0.9 采样得到的“老师分布”本身弱于 greedy、LoRA 容量小、只训 2 epoch、单轮迭代。笔记见 `notes/day27.md`。
## 阶段 3：Agentic RL——多轮工具调用（Day 28–37）

产出：核心结果，即带工具的 RL 和三个 baseline 的对比，以及一组消融实验。

- [x] **Day 28**：读 verl 多轮工具调用：`ToolAgentLoop` 的四状态机（处理完工具回 generating）、工具结果以 `role: tool` 进 messages 且 **mask=0**（`continuous_token.py:393`，工具 token 不进 loss）、`BaseTool` 的 create/execute/release 是**每次调用**都走一遍（不是每轮 rollout）、三种终止条件（长度/assistant_turns/user_turns）。源码拉到 `third_party/verl-read/multiturn/`，提纲 `notes/day28.md`。**决定**：沙箱做无状态（每次调用新进程），靠 prompt 说明；Day 29 直接包 `PythonTool(BaseTool)`。
- [x] **Day 29**：把沙箱接进 verl 的工具接口。`tools/python_tool.py`：`PythonTool(BaseTool)`，`create` 发 instance_id 并记预算、`execute` 用 `asyncio.to_thread` 调 `run_python`（避免阻塞事件循环）、`release` 清理；工具奖励先恒为 0（Day 34 消融用）。返回文本复用 `format_observation`，和 baseline 1 逐字一致。8 个单测（正常/报错/超时/截断/缺参/预算覆盖/重复释放），另加 `learn/day29_asyncio/demo_executor.py` 实测「直接阻塞 3.01s vs to_thread 并发 1.01s」。**决定**：沙箱无状态，每次调用新进程。关键认知：`create/release` 是**每次调用**而不是每轮 rollout（`tool_agent_loop.py:472-496`），所以跨轮状态只能放 `agent_data.extra_fields`。
- [x] **Day 30**：工具版数据和工具配置。`data/tool_datasets.py` 复用 `build_records`（加了 `system_prompt` / `extra_extra_info` 两个参数），工具版只换 system prompt 并在 `extra_info` 里加 `need_tools_kwargs` + `tools_kwargs`（超时/内存/截断 → `create_kwargs`）。`configs/tools/python_tool.yaml` 按 verl `tool_registry.py:55-78` 的格式声明工具类（`class_name` 要能被 import，启动脚本里把 `src/` 加进 `PYTHONPATH`）。`configs/grpo_tool_qwen3_1_7b.sh` 打开 multi_turn（hermes 解析器、4 轮、response 2048）。11 个新测试。**待冒烟验证**：vLLM 后端能否跑多轮、工具 token 的 mask、工具调用率。笔记见 `notes/day30.md`。
- [x] **Day 31 准备（工作日，1 小时）**：搞清「工具 token 不进 loss」的完整链路——mask 在两次 merge 时标好（assistant→1、context→0、boundary→0），loss 侧靠 `agg_loss(loss_mask=response_mask)` 聚合，mask=0 的位置不产生自己的 loss 项但仍留在 attention 上下文里。产出：`src/agentic_rl/tools/mask_report.py`（切 mask 段 + 判三条性质）、`debug_agent_loop.py` + `configs/tools/agent_loop_debug.yaml`（冒烟时打印 `[mask-debug]`，不改 verl 源码）、`scripts/inspect_tool_rollout.py`（dump 汇总 + 轨迹）、训练脚本加 `MASK_DEBUG` / `DUMP_DIR` 开关、`learn/day31_mask/toy_mask_grad.py`（实测 `logits.grad[1]==0` 但 `embedding.grad[1]>0`）。17 个新测试。笔记见 `notes/day31.md`。
- [x] **Day 31 补充（工作日，2026-11-13）**：把上云流程封成脚本（`sync.sh` → `preflight.sh` → `day31.sh` → `baseline1.sh` → `train_tool.sh` + 看门狗 → `finish_tool.sh` 自动合并评测 → `pull.sh`），`setup.sh` 盘保留时跳过安装、驱动 < CUDA 13 直接停；用 Qwen3 tokenizer 量出 MATH 有 17 条 prompt 超 768 会被静默丢掉，`max_prompt_length` 改 1024；`plot_training.py` 支持带工具日志；发现 `agent_loop/tool_calls` 是耗时秒数不是次数并修正；学习 loss 聚合四种模式（`learn/day31_loss_agg/`）与格式分对 advantage 的影响（`learn/day31_reward/`）。**另加**：精读 ReTool（§2 方法 + §3.3 行为分析）并对着我们的设计回答 4 个对照问题（`notes/day31.md` §5.2.1）；`inspect_tool_rollout.py` 补三个 Day 32 要看的指标——执行成功率（`exit_code=0`，会跳过 `<tool_call>` 块里模型自己打印的假头）、首次调用位置、按 acc 分层看长度与成功率，另加多 step 趋势表（新增 7 个测试，现共 164 passed / 1 skipped）。
- [x] **Day 31**：工具 GRPO 冒烟（2026-11-16 在 Colab L4 24GB + 52GB RAM 上跑通）：通过 `bore.pub` 固定端口 SSH 隧道直连托管，查出之前 2×4090 OOM 的根因是 verl 默认 `actor/ref.fsdp_config.model_dtype=fp32`（单份 6.88GB，配合 `CPUOffloadPolicy(pin_memory=True)` 占 27GB `shmem-rss` 锁页内存）且 FSDP1 `get_per_tensor_param` 整模型搬运占显存；切换 `strategy=fsdp2` + `model_dtype=bfloat16` + `offload_policy=true` 后省下 ~17GB 内存与 ~11GB 显存，在单张 24GB L4 上以 **`TRAIN_BS=32` 同口径**完整跑通 2 步冒烟（512 条轨迹：调用率 89.5%→91.8%，执行成功率 73.8%→82.0%，答对组执行成功率 96.0%，`[mask-debug]` 确认工具观察段 `mask=0` 且捕捉到多轮报错自我修正轨迹，`global_step_2` 存盘并 9 秒合并出 3.3GB HF 权重）。**同日重跑对齐 `--max-turns 4` 与无状态 prompt 的 Baseline 1 全量**：GSM8K **46.0%**（`tool_calls=1.03, turns=2.01`；旧 3 轮版 56.0%）、MATH-500 **38.8%**（`tool_calls=1.25, turns=2.15`），并接力启动 120 步正式训练。笔记见 `notes/day31.md` §8。
- [x] **Day 32**：看训练曲线：reward、工具调用率、调用成功率、平均轮数、回答长度；有问题就调整后重启。笔记见 `notes/day32.md`。
- [x] **Day 33**：评测带工具 GRPO，完成四组对比：prompt Agent、SFT、纯推理 RL、带工具 RL，填结果表。笔记见 `notes/day33.md`。
- [ ] **Day 34 [周末]**：消融：奖励塑形——加不加「调用工具奖励」，观察是否出现 reward hacking（比如为了拿奖励无意义地调用工具）。（`TOOL_REWARD_WEIGHT` 代码与单测已完成；2026-11-19 完成前置失败模式分析与指标口径，见 `notes/day34.md`：`w_tool=0` 那组数据已有（Day 33 step140），**只需新跑 `w_tool=0.1` 一组 140 步**，判决标准已预注册）
- [ ] **Day 35**：评测消融实验，画对比图。
- [x] **Day 36**：案例分析：全量失败模式定量拆解（Base ReAct GSM8K 48.8% 属于「调 1 次仍错/抢跑建模」、C MATH 7.8% 死于报错/超轮、E-cost 砍半报错）+ 6 组真实同题配对案例（GSM8K `id=1`、MATH `algebra/2193`、`precalculus/34`、`musttool` 双盆地 `easy-001`/`long_sum-001`、4B 零调用接口税 `algebra/2700`），详见 `notes/day36_cases.md`。
- [ ] **Day 37**：机动日。阶段 3 最容易超时，留给调试和补跑。

## 阶段 3.5：冷启动 SFT + 二次 RL（主方法升级，2026-11-19 定；带前置门禁）

动机（数据在 `notes/day34.md`）：带工具 GRPO 的差距主要不是"不会调工具"，而是挂上 ReAct 格式后原本会做的题做错了——纯推理 CoT 78.2% / 纯推理 RL 83.2%，prompt ReAct 零训练掉到 46.0%。所以冷启动 SFT 要教的是**格式**，不是数学。

**门禁：S1、S2 任一步没效果，就不做 S3。**（顺序按信息量排，不按省时间排）

- [x] **S1 干预评测（2026-11-20 完成，1.40 CU）**：同一份 step140 权重、换 prompt 拿掉工具（`zeroshot_ckpt`）。**结果：GSM8K 78.2% vs 67.2%（工具净亏 11.0 点，净损 145 题）；MATH 66.2%@2048 vs 52.4%（净亏 13.8 点，净损 69 题）**。顺带发现 MATH 全线被 1024 单轮上限低估 6–8.6 点，所有 MATH 数字需按 2048 重测。详见 `notes/day34.md` §11。⚠️ 原设计的 `--max-turns 1` 无效（量到的是截断 ReAct，GSM8K 只剩 19.1%），已改为换 prompt 并加守卫。
- [x] **S1.5 Prompt 消融（2026-11-20 完成，1.22 CU）**：三个变体只改 system prompt。**GSM8K：default 67.2% → plan_first 71.5%（+4.3）→ selective 72.6%（+5.4）**；**MATH：52.4 / 52.8 / 52.2，纹丝不动**。结论：GSM8K 病根是「不先建模就抢跑写代码」（prompt 就能收回一半差距，且 selective 把调用从 0.78 降到 0.72、错误 9→5）；MATH 的 13.8 点差距不是格式问题，prompt 无效。详见 `notes/day34.md` §12。⇒ **S3 的增量门槛定为 ≥ 5.4 点**（否则不如改 prompt）。
- [~] **MATH 全组按 2048 重测**：**做不成**——纯推理 GRPO 与 LoRA SFT 的合并权重没有归档（Day 24–27 的临时盘），本地 `checkpoints/` 只有 MiniMind + tokenizer。可做部分已完成（base 64.2 / tool-RL 66.2 / 带工具 52.0）。论文与简历必须标注 1024 与 2048 两种口径，不能混着比。详见 `notes/day34.md` §13.2。
- [x] **S1.6 `cot_first`（2026-11-20 完成，0.89 CU）**：**GSM8K 67.2% → 77.5%（+10.3，天花板 78.2）**，调用 0.78→0.40、错误 9→0；同题配对显示「调 1 次」子集 +0.4 点——**工具不再亏，损耗全在提示词形态**。**MATH 52.4% → 56.6%（+4.2）**，仍比纯 CoT 低 7.0 点（即使 0 次调用），且单轮 4096 反而 55.2% → 不是长度问题，是「工具 schema 在场」本身。详见 `notes/day34.md` §14。
  ⇒ 判决：GSM8K 用 `cot_first` 即可（无需训练）；MATH 只能靠 S3 或「不用工具」。
- [x] **S1.7 schema 隔离（2026-11-20 完成，0.51 CU）**：同一段 `cot_first` 文字、不传 `tools=`。**GSM8K 78.9%（调用 0.01）、MATH 61.8%（调用 0.03，+5.2）** → 7 点损耗里 5.2 点来自 schema，剩 4.4 点是提示词文字本身。完整阶梯见 `notes/day34.md` §15。
  ⇒ **S3 门槛第三次上调：工具路线必须打赢最好的无工具配置（MATH ≥ 66.2、GSM8K ≥ 78.9），做不到就别上工具**，并把这条写进 README 的 limitations。
- [x] **补测 base + `cot_first`（2026-11-22，1.65 CU）**：GSM8K **74.9%** / MATH **52.2%**。分解出贡献比例：GSM8K 的 29 点缺口里提示词解释 28.9、RL 只 +2.6；MATH 提示词 +13.4、RL +4.4。证据链闭合，详见 `notes/day34.md` §19。
- [x] **S1.8 2×2 补齐（2026-11-20 完成，1.21 CU）**：干净 CoT 文字 + 有 schema → GSM8K 75.6 / MATH 61.8。**MATH 上两个税各自 4.4 点、近似可加**（schema −4.4，提到工具的文字 −4.4，合计实测 −9.6）；**GSM8K 上 `cot_first` 文字把 schema 的代价吸收掉了**（77.5 vs 干净文字 75.6）。详见 `notes/day34.md` §16。
  ⇒ 阶段 3.5 的**前置诊断到此结束**：结论是「工具形式本身有 ~9.6 点成本，MATH 上补不回来」。下一步是 S3（改权重，门槛 MATH ≥ 66.2）或直接转 Day 38 写 README/简历，把 2×2 当核心图表。
- [ ] **S2 二阶段 RL（L4 ~10 h / 60 步）**：从纯推理 GRPO 的 500 步 checkpoint 直接做工具 RL，不改数据。若能把 67.2% 拉回 75+，说明病根只是初值被 base 拖累，S3 的收益空间要重新估。**开跑前必须先测格式合规率与全 0 组占比，并打开 DAPO 的 `filter_groups`**，否则步数会烧在零梯度 batch 上。
- [~] **S3 冷启动 SFT + RL（2026-11-30 三轮全败，见 `notes/day45.md`）**：
  用 deepseek-v4.1-flash（reasoning_effort=high + function calling）真跑沙箱，合成 4044 条 ReAct 轨迹
  （G4/A100 同口径格式校验通过、`no-call` 负样本 0 泄漏），再全参 SFT。**三次尝试调用率都是 0**：
  lr 5e-5/2 epoch → 三格评测 0.00；补 think 块 → 冒烟 0/5、teacher-forced loss 0.71；
  lr 2e-4/3 epoch + 负样本 15% → 训练中探针 120 步全是 0/3。
  排查掉三个真 bug（loss 打印少乘 grad_accum、训练/推理 think 块不一致、探针误定位到 system 段），
  并验证训练器数学与 HF 一致、梯度 100% 覆盖、调用 token 全在 loss 内。
  ⇒ **负结论：4000 条合成轨迹教不会 1.7B 在特定位置发 `<tool_call>` 这个单 token 决策。**
  下一轮改为 **C：拿 E8 权重当初始点只学「不该调时别调」**（`scripts/colab/run_c.sh`，
  `SELECTIVE_REWARD_WEIGHT` 0.2→1.0，100 步）。
  原计划的子项（数据来源 / 合成方式 / 格式铁律）均已实现并留在仓库：`scripts/synth_teacher_traces.py`、
  `scripts/validate_sft_data.py`、`scripts/build_sft_tool_parquet.py`、`sft_tool.py --probe-every`。
  - 数据来源：强模型（纯推理 RL checkpoint）的**正确 greedy 轨迹**，不是 T=0.9 自采样（Day 27 的教训：老师比 greedy 弱，只涨 +1.1）。
  - 合成方式：`scripts/synth_tool_traces.py` —— 把 CoT 里值得外包的算术替换成真实沙箱调用，推理文字不动；最终答案仍判对才保留；另混 30% 「不调工具」正确样本保住选择性调用。
  - 格式铁律：assistant 的 `content` 不含 `<tool_call>` 文本，调用放 `tool_calls` 字段；工具回包是 `role: "tool"`（对齐 `verl` 的 `ToolAgentLoop`）。写错不会报错，只会让效果莫名变差，测试已钉住。
  - 已就绪：合成脚本 + 12 个单测（`tests/test_synth_tool_traces.py`）；真实 CoT 上 200 条抽样覆盖率 60.5%（LaTeX `\frac`/`\times` 已归一化）。
- [ ] **S4 全量评测 + 四/五组对比表更新**：若 S3 成立，README 和简历的主方法描述同步升级。

DAPO 精读记录（四招 → 本项目映射 → 三条核对清单 → 面试口径）：`notes/day35.md`；上机命令与门禁判读：`notes/day34.md` §10。

## 阶段 3.6：工具价值的上界实验（选做，不急；2026-11-22 定）

背景：S1–S1.8 + base 补测已经把「接口代价」拆到位（提示词 +28.9/+13.4 ≫ RL +2.6/+4.4）。
剩下唯一没回答的战略问题是：**工具在"必须用工具"的题上到底能不能赢**。以下按信息量/成本比排序。

- [x] **E1 必用工具集（2026-11-24 完成，G4 抢不到改 T4 + A100）**：**base 挂工具 79.5% vs 纯CoT 58.5%（+21，工具在这类题上确有价值）**；但 **step140 挂工具只有 55.5%、调用率 0.01**——RL 把工具关掉了，控制组 easy 仍 98% 证明不是模型坏了。结论：工具价值取决于任务类型；选择性调用被过度优化会在该用工具时也不调。详见 `notes/day34.md` §21。
  `scripts/build_musttool_set.py` 生成 200 题 / 6 家族（big_mul、big_div、long_sum、mod_pow、iterate 为难题，easy 为控制组）；
  `scripts/colab/run_enhance.sh` 一个批次跑 E1（A base+纯CoT / B base+连续解 / C step140+连续解，按家族拆判读，C 缺权重自动跳过）+ E2 方差底 + E3 base 2×2 补格；
  6 条单测覆盖确定性、gold 独立复算、难度前提、schema 兼容。若工具在这类题上净正，项目结论改成「工具该用在哪」；若仍净负，「1.7B 上工具无价值」被钉死。
- [ ] **E2 方差底（0.3 CU，第一优先）**：同一配置重复 2–3 次 greedy 评测，量出 run-to-run 波动。
  用来判断 +2.6 / +4.4 是否可写进结论。
- [ ] **E3 base 的 2×2（0.6 CU）**：补 `base+plain+schema` 与 `base+cot_first+无schema` 两格，确认 schema/文字两税与训练无关。
- [ ] **E4 4B eval-only（1–1.5 CU）**：Qwen3-4B 上跑纯CoT 与 `cot_first`，看税是否随规模缩小（不训练）。
- [ ] **E5 零优势组统计（0.3 CU）**：带 `DUMP_DIR` 重跑 10 步冒烟，统计 `acc∈(0,1)` 组占比，解释 RL 为何只有 +2.6。
- [ ] **E6 「用工具验证」SFT+RL（8 h+）**：**前置依赖 E1**——只有 E1 证明工具在必须用时确有价值才对。
- [x] **E7 选择性调用奖励 140 步（2026-11-25 完成，G4，6 h）**：先修了一个致命配置 bug——verl 0.9.1 reward-loop 下自定义判分要设 `reward.custom_reward_function.path`，只设顶层 legacy 字段时**我们的 `compute_score` 从未被加载**（import 级探针实证），所有旧训练（含旧 step140）实际用的是 verl 自带 0/1 判分。修好后把 musttool 混进训练集 30%（纯 GSM8K/MATH 只有 12.5% 样本命中奖励家族），140 步评测：**同 prompt base 83.0% → 新 ckpt 98.0%（+15.0）**；cot_first 口径 base 79.0 / 旧 step140 54.5 / 新 ckpt 79.0。结论：**旧 RL 的「弃用工具 + 崩塌」被治好，但选择性没学会**（easy/big_mul 调用率仍 1.00，惩罚 w/4=0.05 太弱）。详见 `notes/day41.md`。
- [x] **E8 惩罚拉平的对照（2026-11-29 完成，实测 7 h）**：惩罚从 `−w/4` 提到 `−w`（0.05→0.20）重跑 140 步等效。**结果：调用率完全没动**（easy/big_mul 仍 1.00），但准确率全面上涨：musttool **99.5%**（原 99.0）、GSM8K **68.7%**（原 63.7）、MATH **52.8%**（原 47.8），方差底 0.39。**判决：标量奖励塑形调不出「选择性调用」**，转 S3。混淆项（惩罚加大 = 训练信号变多）写入 limitations。详见 `notes/day43.md`。
  **（2026-11-27 前置工作已完成，见 `notes/day42.md`）**：开关已参数化（`AGENTIC_RL_SELECTIVE_PENALTY_RATIO`，默认 0.25 = 旧口径，设 1.0 = 对称）；
  2 步冒烟验证 `penalty_ratio=1.0` 真的进了梯度（dump 出现 −0.1 分数档）；
  **P1 prompt 捷径已证伪**（`family_hint` 把 long_sum 家族压成 0 调用、准确率 100%→50%，总分 99.0→92.5），所以必须靠训练。
  A100 实测 **191 s/步 → 140 步约 7.4 h、约 110 CU**（比原估的 6 h 贵）。
- [ ] **E9 gsm8k 同口径基线**：base + 默认 ReAct prompt 在 gsm8k 全量（1319）上的 acc，用来判断新 ckpt 的 61.9%（cot_first 口径）有没有回退。

学习清单（与实验并行，不占 GPU）：
- 文献：Search-R1 / ToRA / PoT 的 tool-use 结果，对照本项目「工具净负」的结论是否被支持或反驳
- DAPO §3.2 dynamic sampling 的**实现**（`filter_groups` 的源码路径，不只是 config 键名）
- 评测方法：greedy 评测的重复性、bootstrap 置信区间、子集评测的偏差（本项目已踩过一次）

## 阶段 3.7：零方差死锁破解、E-cost 帕累托前沿与 `cot_first` 原生 RL（2026-12-02 定，2026-12-05 完成，见 `notes/day47.md`）

三档「按家族罚错」的惩罚（0.05 / 0.20 / 1.00）都没能让 `easy` 的调用率下降（见 `notes/day45.md` §9）。
**真正算法根因（Step 0 探针实证）**：旧训练配置 `T=0.7, top_p=0.8` 截断了低概率 no-call 分支，导致 `e8_step100` 在 `easy` 上 20/20 题全部 8/8 调工具（**GRPO 组内零方差死锁，混合组 0.0%**）；解锁到 `T=1.0, top_p=1.0` 后，`easy` 有效混合组瞬间跳到 **90.0%**，同时难题调用保持 **98.8%**。

同时把奖励改为与家族无关的按次收费：`score = 1.0×答对 + 0.1×格式 − δ×实际执行次数`（**`SELECTIVE_REWARD_WEIGHT=0.0`**，训练与评测彻底解耦）。

- [x] 代码：`AGENTIC_RL_CALL_COST`（默认 0）+ 修复 `auto_ecost.sh`/`run_ecost.sh` 默认关家族惩罚 `W=0.0` + 零方差探针 `scripts/probe_zero_var.py` + 数据构建支持 `--prompt-variant cot_first` + `sft_tool.py --fp32-master` + 单测（219 passed / 1 skipped）
- [x] 环境：AutoDL vGPU-48G 无卡模式准备 + 排掉 `uvloop`/`TransferQueue`/vGPU NCCL PFN SIGSEGV（单卡 `VERL_DIST_BACKEND=gloo`）/`transformers 5.x` hub kernels（`USE_HUB_KERNELS=0`）
- [x] **补齐 C 的 MATH-500**：**53.0%**（`tool_calls=1.00`, `errors=39`），闭合三档家族惩罚曲线
- [x] **跑 E-cost 帕累托前沿（`W=0.0, T=1.0, top_p=1.0`）**：
  - `δ=0.3`（E8 续训 25 步）：musttool **99.5%** (0 错) / GSM8K **73.2%** (`calls=0.51`, ↓37%) / MATH-500 **56.0%** (`calls=0.73`, 报错 39→18，调 1 次子集 64.4% > 0 调用 55.0%)
  - `δ=0.5`（d03 续训 +25 步）：musttool **97.0%** / GSM8K **73.0%** (`calls=0.25`, ↓69%) / MATH-500 **57.2%** (`calls=0.49`, 调 1 次 61.9% > 0 调用 58.3%) —— **帕累托支配（调用砍半、两项推理全涨、musttool 守住 97%+）**
- [x] **跑 `cot_first` 原生工具 RL（base 起步 50 步，`δ=0.2, W=0.0`）**：GSM8K **77.7%** (1 错，打平纯 CoT 78.2%) / MATH-500 **59.2%** (4 错，相对 `base+cot_first` **+7.0 点**) / musttool **74.0%**，且**首次将 `easy` 压到 0.0% 调用 / 100.0% 正确**；与 E8 起点构成 **Initial Policy Basin（初始策略吸引子）** 对照

## 阶段 3.8：收官短机（2026-12-06 完成，约 3.5 h / ¥10，见 `notes/day48.md`）

- [x] **收官 1（~2.8 h）**：`cot_first` + 极轻成本 `CALL_COST=0.05`（从 base 起步 50 步，`W=0.0`）—— GSM8K **77.9%**（0 报错，打平纯 CoT 78.2%）/ MATH-500 **60.4%**（相对 `base+cot_first` **+8.2 点**，纯工具 RL 首次破 60%，1 调用子集 61.2% ≈ 0 调用 61.4%）/ musttool **70.5%**（`easy` 0.0% 调用 / 100% 正确），双重坐实初始策略吸引子主导收敛盆地
- [x] **收官 2（5 min）**：`sft_tool.py --fp32-master` 跑 60 步探针（`--probe-every 20`）—— loss 降得更快（`9.67→2.92`），但 step 20/40/60 探针仍全为 **0/5** → 彻底排除 `bf16` 精度下溢假设，负结论钉死在 off-policy 分布偏移
- [x] **收官 3（10 min）**：`Qwen3-4B` MATH-500 eval-only 2 格（tok2048）—— 纯 CoT **73.0%** vs `cot_first` 挂工具 **67.4%**（**接口税 −5.6 点**，calls=0.21，0 调用 71.3% / 1 调用 48.1%）；对比 1.7B（−12.0 点）证明规模扩大仅缩半、无法根除接口税

## 阶段 3.9：双教师在策略蒸馏 MOPD（2026-12-07 完成，RTX 4090 48G 仅 18 分钟 / <¥1，GPU 实验终极封板，见 `notes/day50_mopd.md`）

- [x] **零 `verl` 依赖纯 PyTorch 双教师 MOPD 实现 + 9 项单测**：`src/agentic_rl/distill/mopd.py`、`scripts/train_mopd.py`、`scripts/eval_react_hf.py`、`scripts/cloud/run_mopd.sh`、`tests/test_mopd.py`（双专家按题型路由 + 跨 Prompt 逐 token 严格对齐 + 分块全词表 Generalized JSD + `response_mask=0` 屏蔽工具回包 + 本地 0.5B 2 步真跑沙箱冒烟通过）
- [x] **40 步双教师融合（`ecost_d05` + `cotfirst_d005` → `mopd_qwen3_1_7b`，`cot_first` 统一接口）**：第 25–40 步连续 16 步 `tool` 池 `calls=1.00, acc=100%` 满贯、`easy` 探针 `0/5`；全量三格评测 **`musttool` 200/200 = 100.0%（`easy` 0.0% 调用 / 100% 正确，5 个难题家族 100% 精准 1 调用含未路由的 `big_mul` 零路由泛化 100%）/ GSM8K 73.5% (`calls=0.09`) / MATH-500 57.6% (`calls=0.07`, 3 错)**，全面帕累托支配 `ecost_d05` 并以 **77.0% 三榜综合均分**登顶全项目第一
- [x] **开源发布与双向互链（2026-12-07）**：修复 `transformers 5.x → 4.x` tokenizer 兼容性并本地加载自检通过；模型权重上线 HuggingFace [`XinkangKK/Qwen3-1.7B-Math-Tool-MOPD`](https://huggingface.co/XinkangKK/Qwen3-1.7B-Math-Tool-MOPD)，代码仓上线 GitHub [`EurekaKK/agentic-rl-math`](https://github.com/EurekaKK/agentic-rl-math)，完成 Model Card / README / 简历双链。

## 阶段 4：前沿精读、八股整合与模拟面试（Day 38–45）

- [x] **Day 38（提前完成 2026-11-20，2026-12-07 终极更新）**：`README.md` —— 全套实验对比表 + 诊断阶梯 + 2×2 归因表 + E-cost 帕累托前沿 + 4B 跨规模 + MOPD 终极融合 + 4 张结果图 + 开源双链。
- [x] **Day 39**：简历项目描述（STAR 格式，带具体数字与开源双链），见 `docs/resume-star.md`。
- [x] **Day 40**：准备「项目被深挖」的 20 个问题和回答（覆盖定位/GRPO/多轮与 MOPD/verl 与 FSDP2 工程/边界与 Future Work），见 `docs/interview-qa20.md`。
- [x] **MiniMax M4 精读 × 项目 × 八股（4 天全通关，2026-12-08 ~ 12-12）**：
  - [x] **M4-Day 1（架构与 KV 显存墙，2026-12-08）**：超稀疏 MoE（2.74T/66B、前 4 Dense + 后 64 MoE、384 选 4 + 1 Shared、无辅助损失负载均衡）+ **MSA2 块稀疏注意力**（128Q 共享 1KV、Lookahead Index）+ **MFlashKV** SSD 异步卸载；同步吃透 **MHA/GQA/MQA/MLA、RoPE、FlashAttention、KV Cache 显存账**，对照 Day 5–9 手写代码与 24G 卡 KV OOM。笔记与面试定稿见 `notes/m4_day1.md`。
  - [x] **M4-Day 2（后训练 RL 算法谱系，2026-12-09）**：大规模 Agentic RL（占预训练 20%+ 算力）与 **CISPO**（截断重要性采样权重而非 token 梯度，保护 `<tool_call>`/`Wait` 等低概率拐点 token）；同步吃透 **PPO / DPO / GRPO / Dr. GRPO / DAPO / CISPO** 公式、KL（k1/k3）与熵崩，对照 Day 21 推导、Step 0 零方差死锁与 E-cost。笔记与面试定稿见 `notes/m4_day2.md`。
  - [x] **M4-Day 3（多领域融合与在策略蒸馏 MOPD，2026-12-10）**：Scale-Out 28 专家 RL → Scale-In **MOPD（Multi-Teacher On-Policy Distillation）**；同步吃透 **LoRA / 量化 / 离线 SFT vs 离策略蒸馏 vs 在策略蒸馏 / FKL vs RKL vs JSD**，对照 `S3-teacher` 三次全败（`--fp32-master` 排雷）、`S3-onpolicy` 与手写 40 步双教师 MOPD（`musttool 100%`）。笔记与面试定稿见 `notes/m4_day3.md`。
  - [x] **M4-Day 4（Agent 基础设施 Forge V2.0 + 数据飞轮 MSynth，2026-12-12）**：万卡半异步解耦、训推不一致（Train-Inference Mismatch）与 MoE Routing Replay、多轮 `response_mask=0` 梯度真相、RLVR 硬验证器（Mill）与防 Reward Hacking，对照 Day 18/28–31 沙箱 + `asyncio.to_thread` + FSDP2 + `musttool` 造题。笔记与面试定稿见 `notes/m4_day4.md`。
- [ ] **Day 44**：模拟面试：限时 10 分钟讲清楚项目，再回答大厂后训练/Agent 面试官连环深挖。
- [ ] **Day 45**：复盘，结合模拟面试反馈查漏补缺，正式开启春招投递。

## 选做（时间和预算有余再做）

- 消融 2：最大轮数限制，或者组大小 G。
- 1.7B 和 4B 模型对比（4B 用 LoRA）。
- 扩展到检索工具：参考 Search-R1，在 HotpotQA 上用本地 BM25 检索一个小规模 Wikipedia 子集。

---

## 进度落后时的取舍

- **优先级**：baseline 1、2 → 带工具 GRPO → 四组对比 → README 和简历，高于 SFT baseline，再高于消融和选做。
- **阶段 3 卡住**：verl 多轮调用调不通的话，改用 TRL 加自己写的多轮 rollout，或者先只做单轮工具调用。
- **1 月底之前必须写好 README 和简历**，不管实验做到哪一步；没做完的部分标「进行中」。
- **控制花费**：每次开机前写好要跑的命令；能在便宜的卡上做的冒烟测试就不用 80GB 卡；花费超过预算一半时停下来复盘。

## 结果记录

| 方法 | GSM8K | MATH-500 | 平均工具调用次数 | 备注 |
|---|---|---|---|---|
| Zero-shot CoT | 78.2% | 58.2% | – | A100 全量评测，MATH 有 123 条截断 |
| Prompt ReAct Agent | 46.0% (旧 56.0%) | 38.8% | 1.03 / 1.25 | baseline 1（对齐无状态 prompt + 4 轮上限）；比 CoT 低 32.2 / 19.4 点 |
| 纯推理 GRPO | **83.2%** | **62.6%** | – | baseline 2；400 步 + 续跑 100 步（kl 0.01、T=0.7），相对 base +5.0 / +4.4 |
| LoRA SFT | 79.3% | 59.0% | – | baseline 3；自采样 RFT，+1.1 / +0.8 |
| 带工具 GRPO | **67.2%** | **52.4%** | 0.78 / 0.88 | 主方法（140 步：0→40→100→120→140）；相对 ReAct baseline **+21.2 / +13.6**，报错数降 57% / 61% |
| **（Day 42 重测）base，tok2048** | **46.7%** | **39.4%** | 1.06 / 1.31 | 同口径对照，A100 bf16 |
| **（Day 42 重测）带工具 GRPO sel140mix，tok2048** | **63.7%** | **47.8%** | 0.84 / 1.11 | **+17.0 / +8.4**；同机三次方差 stdev 0.39 |
| **E8 对称惩罚（0.25→1.0），tok2048** | **68.7%** | **52.8%** | 0.81 / 0.96 | 相对 sel140mix **+5.0 / +5.0**；musttool 99.5%；但 easy/big_mul 调用率仍 1.00 → 选择性没学会 |
| **C：惩罚与答对同级（w=1.0），从 E8 续训 20 步** | **72.7%** | **53.0%** | 0.80 / 1.00 | musttool 99.5%，`easy` 调用率仍 1.00（Step 0 探针实证：旧 `T=0.7, top_p=0.8` 导致 100% 零方差死锁） |
| **E-cost `δ=0.3`（W=0，T=1.0，E8 续训 25 步），tok2048** | **73.2%** | **56.0%** | **0.51 / 0.73** | musttool **99.5%** (0 错)；GSM8K/MATH 调用降 37%/24%，MATH 报错砍半（39→18），调 1 次子集 64.4% |
| **E-cost `δ=0.5`（W=0，T=1.0，d03 续训 +25 步），tok2048** | **73.0%** | **57.2%** | **0.25 / 0.49** | musttool **97.0%**；调用降 69%/49% 同时准确率反超 E8 +4.3/+4.4（帕累托支配）；`default` 组 MATH 最高 |
| **`cot_first` 原生工具 RL（base 起步 50 步，`δ=0.2`），tok2048** | **77.7%** | **59.2%** | **0.06 / 0.11** | 相对 `base+cot_first` +2.8/+7.0，仅 1/4 报错；musttool 74.0%，**首次将 `easy` 压到 0.0% 调用 / 100% 正确** |
| **`cot_first` 原生工具 RL（base 起步 50 步，`δ=0.05`），tok2048** | **77.9%** | **60.4%** | **0.09 / 0.15** | **纯工具 RL 历史最高**（0/5 报错，GSM8K 打平纯 CoT 78.2%，MATH 首破 60% 且 1 调用 61.2%≈0 调用 61.4%）；musttool 70.5%（`easy` 0% 调用） |
| **双教师 MOPD 融合（40 步 / 18 min，`cot_first`），tok2048** | **73.5%** | **57.6%** | **0.09 / 0.07** | **三榜均分全项目第一（77.0%）**：`musttool` **100.0%（200/200 理论满分，`easy` 0% 调用，`big_mul` 零路由泛化 100%）**，全面帕累托支配 `ecost_d05`（3 报错） |
| **Qwen3-4B eval-only（纯 CoT vs `cot_first`，tok2048）** | – | **73.0% / 67.4%** | – / 0.21 | 跨规模接口税实证：4B 上仍有 **−5.6 点**接口税（1.7B 为 −12.0 点），规模放大仅减半、无法根除 |
