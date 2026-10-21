# Day 8：MiniMind 上手：环境、数据和训练全流程

## 已经准备好的（不用你做）

- **补跑 Day 7 的 GPU 检查**：bf16 矩阵乘法实测 244 TFLOPS，约为 A800 标称峰值 312 TFLOPS 的 78%；Day 6 手写的 Block 用 Qwen2.5-1.5B 的宽度（C=1536，12 头，T=1024，batch 8）前向、反向正常，峰值显存 2.3 GiB。
- **代码**：MiniMind clone 到 `third_party/minimind`（commit `f659b55`，已加进 `.gitignore`），本地可以直接读，rsync 时会一起同步到服务器。
- **依赖**：只给 `llm` 环境加了训练脚本实际 import 的 `transformers==4.57.6` 和 `datasets==3.6.0`，记在 `requirements-llm.txt`。没装 MiniMind 的全部依赖，因为它锁定的 `trl==0.13.0` 等旧版本会和阶段 2 冲突。swanlab 只在加 `--use_wandb` 时才用到，暂时不装。
- **冒烟测试**：在 GPU 上加载 MiniMind 的默认配置，参数量 63.9M，前向正常。
- **数据**：下载到服务器的 `/home/zhangke/datasets/external/minimind_dataset/`，共约 3 GB，每个文件都用 sha256 校验：

  | 文件 | 大小 | 用在 |
  |---|---|---|
  | `pretrain_t2t_mini.jsonl` | 1.2 GB | 预训练（Day 10） |
  | `sft_t2t_mini.jsonl` | 1.6 GB | SFT（Day 11） |
  | `dpo.jsonl` | 53 MB | DPO（Day 13） |
  | `rlaif.jsonl` | 24 MB | PPO、GRPO |
  | `agent_rl_math.jsonl` | 18 MB | 多轮工具调用 RL，和主项目同方向 |

## 下载踩过的坑

- ModelScope 单连接只有约 0.2–0.5 MB/s，hf-mirror 单连接约 2 MB/s。hf-mirror 会把请求重定向到 Hugging Face 的存储地址，这个签名地址一小时后过期。
- 服务器上没有 aria2c 这类多线程下载工具，所以写了一个脚本：把文件按字节范围切成 8 段，用 curl 并行下载，拼起来以后，用 `x-linked-etag` 响应头里的 sha256 校验。脚本在 `scripts/download_minimind_data.sh`，5 个文件约 2.9 GB，用了 27 分钟，全部校验通过。

## 今天你要做的

**通读 `third_party/minimind/README.md`，画出 MiniMind 的整个训练流程。** README 很长，按下面的顺序读，不用每个字都看：

1. 「Ⅱ 🛠️ 模型训练」（第 273 行起）：怎么下载数据、怎么启动训练
2. 「Ⅰ Tokenizer」到「Ⅴ MiniMind 训练数据集」（第 369–553 行）：每个阶段用什么数据、是什么格式
3. 「结构」「模型配置」（第 554–613 行）：对照 Day 5、Day 6 学过的组件
4. 「Ⅱ 主要训练（必须）」到「Ⅳ 强化学习（可选）」的开头（第 669–910 行）：每个训练阶段在做什么。RL 的具体算法留到 Day 13 和阶段 2 再细读

### 要画的流程图

在下面「我的训练流程图」里画，用 Mermaid（`flowchart LR`）或 ASCII 都行。每个阶段写出这四样东西：

- 用哪个**训练脚本**（`trainer/` 下）
- 用哪个**数据文件**
- 从哪个**权重**开始（`--from_weight`），保存成什么权重（`--save_weight`）
- 这个阶段的**目的**，一句话

提示：可以 `grep "from_weight\|save_weight\|data_path" trainer/train_*.py`，看每个脚本的默认参数，把各个阶段串起来。

### 读完回答

1. 预训练、SFT、DPO 三个阶段的训练数据各是什么格式？各打开一行看看。在服务器上运行 `head -c 600 /home/zhangke/datasets/external/minimind_dataset/<文件名>`。
2. 哪些阶段是必须的，哪些是可选的？只做预训练、不做 SFT，模型能和人对话吗？为什么？
3. 默认配置的 `hidden_size=768`、`num_attention_heads=8`、`num_key_value_heads=4`、`intermediate_size=2432`、`vocab_size=6400`、`rope_theta=1e6`，分别对应前几天学的哪个概念？每个注意力头的维度是多少？
4. MiniMind 的词表只有 6400，Qwen2.5 有 15 万。词表小有什么好处和坏处？（提示：想想 embedding 的参数量，以及同一句话会被切成多少个 token。）
5. README 里说，用一张什么样的显卡、多长时间、多少钱能训练出 MiniMind？在我们的 A800 上，你估计预训练加 SFT 要多久？
6. `trainer/` 下还有 `train_grpo.py`、`train_agent.py`，和我们阶段 2、3 的项目有什么关系？只需要看 README 里怎么介绍它们，不用读代码。

## 训练流程图

根据 README 和 `trainer/train_*.py` 的默认参数整理（Claude 画）。每个方框依次写：脚本、起点权重、目的。箭头上是保存的权重文件。

```mermaid
flowchart LR
    subgraph MAIN["必须"]
        direction LR
        T["⓪ Tokenizer（已提供）<br/>train_tokenizer.py<br/>词表 6400"] -.-> P
        DP[("pretrain_t2t_mini.jsonl<br/>1.2 GB 纯文本")] --> P
        P["① 预训练<br/>train_pretrain.py<br/>from: none，随机初始化<br/>目的：学词语接龙，积累语言和知识"]
        P -- "pretrain_768.pth" --> S
        DS[("sft_t2t_mini.jsonl<br/>1.6 GB 多轮对话")] --> S
        S["② SFT<br/>train_full_sft.py<br/>from: pretrain<br/>目的：学对话模板、指令跟随、工具调用格式"]
    end

    S -- "full_sft_768.pth" --> HUB(("full_sft<br/>所有可选阶段<br/>都从这里出发"))

    subgraph FT["可选：微调"]
        direction TB
        L["LoRA<br/>train_lora.py<br/>只训练低秩矩阵 A、B<br/>→ lora_medical_768.pth"]
        KD["知识蒸馏<br/>train_distillation.py<br/>MoE 教师 → dense 学生，CE + KL<br/>→ full_dist_768.pth"]
    end

    subgraph RL["可选：强化学习"]
        direction TB
        DPO["DPO<br/>train_dpo.py，dpo.jsonl<br/>chosen / rejected 偏好对<br/>→ dpo_768.pth"]
        PPO["PPO<br/>train_ppo.py，rlaif.jsonl<br/>→ ppo_actor_768.pth"]
        GRPO["GRPO<br/>train_grpo.py，rlaif.jsonl<br/>组内比较算 advantage<br/>→ grpo_768.pth"]
        AG["Agentic RL<br/>train_agent.py，agent_rl.jsonl<br/>多轮工具调用<br/>→ agent_768.pth"]
    end

    HUB --> L & KD
    HUB --> DPO & PPO & GRPO & AG
```

几个读图要点：

- **主线只有两步**：预训练 → SFT。其余阶段按默认参数都是**从 `full_sft` 出发、彼此平行**的，不是串成一条链。想叠加（比如 SFT → DPO → GRPO），要自己改 `--from_weight`。
- **权重文件名**的格式是 `{save_weight}_{hidden_size}.pth`，默认存在 `../out/`；断点续训的文件存在 `../checkpoints/`，名字后面多一个 `_resume`。在服务器上跑时，要用 `--save_dir` 把权重改存到 `/home/zhangke/checkpoints/eureka/llm/` 下，不能留在代码目录里。
- **LoRA 的数据文件 `lora_medical.jsonl` 不在现在的数据集列表里**，Day 12 要另找数据，或者自己构造一份小数据。
- **Agentic RL 默认用 `agent_rl.jsonl`（86 MB），今天没下载**，只下载了数学方向的 `agent_rl_math.jsonl`。
- **预训练脚本默认 `max_seq_len=340`**，但 README 建议 mini 数据用约 768。Day 10 启动预训练前要确认用哪个。

## 我的回答

1. 预训练就是简单的文本，训练模型做token接龙；然后sft是会话形式的，分user和consultant，训练模型问答、自我认知、tool call、reasoning等等能力；dpo是rl的一种形式，通过正反数据来是模型对齐数据的偏好
2. 必须的主要是预训练和sft，不做sft模型只能学到不断接龙，并不能很好地跟人对话
3. hidden_size对应n_embd就是channel维度size，attention_heads是q的头数，kv头数是4，然后intermedia_size就是ffn的升维后size，vocab_size就是词表token数，rope_theta应该对应rope的base；除下来一个头的维度是96，然后kv虽然头数变少了，但是也是96，是通过repeat一次合成768的
4. 词表小的好处就是embedding的参数少，然后更简单吧，那坏处就是把句子切成token没有大词表那么精准吧
5. readme是3090、3个小时不到，3块钱就能用预训练和sft的mini数据集训一个模型；主要就是看显卡的算力和显存吧，算力决定了计算的总的耗时（全串行理论），然后显存高可以开更大的batch_size通过提高并行程度来压缩训练时间；具体的参数我就不清楚了
6. grpo是rl的一种算法，主要是优化了不需要critic来拟合优势函数，直接通过组内平均做基线，鼓励比平均高的策略，抑制比平均低的策略；然后agent主要是通过rollout跑出来agent任务轨迹，然后根据reward信号更新权重，不断迭代优化

## 回答批注

- **第 1 题**：对。几处更准确的说法：
  - SFT 的角色是 user 和 **assistant**（助手），不是 consultant。前 2000 行里，约 19% 的 assistant 消息带 `reasoning_content`（思考过程）。
  - DPO 的格式要说清楚：`chosen` 和 `rejected` 是**同一个问题**的两个回答，user 那句完全一样，只有 assistant 不同。模型学的是在这两个回答之间更偏向 chosen。
  - 「DPO 是 RL 的一种形式」要谨慎：DPO 的目标函数是从 RLHF 推出来的，但训练时**不采样、不需要奖励模型**，形式上更像是在偏好对上做监督学习，所以常被叫作「不用 RL 的偏好对齐」。Day 13 推导 loss 时会看到。
  - 还可以补一句三者在 loss 上的区别：预训练每个 token 都算 loss；SFT 一般只对 assistant 部分算 loss（Day 11 看 mask 怎么做）；DPO 比较两个回答在当前模型和参考模型下的概率比。
- **第 2 题**：对。再说一下原因：预训练数据里没有角色标记和对话模板，模型不知道「一轮问话在哪里结束、该轮到自己回答」，只会顺着输入往下续写，比如把问题续写成另一个问题。SFT 教会它对话模板（`<|im_start|>user` 这类特殊 token），以及什么时候该停下来（生成结束符）。
- **第 3 题**：全对，而且自己算出了 GQA 的细节。精确一点：k_proj、v_proj 的输出只有 4 × 96 = 384 维；算注意力时，`repeat_kv` 把每个 kv 头**复制 2 份**（n_rep = 8 / 4 = 2），变成 8 个头，和 q 一一对应。另外：
  - `tie_word_embeddings=True`：embedding 和 lm_head 共用一个 6400 × 768 的矩阵，约 490 万参数。
  - 参数量对得上：每层注意力 768 × (768 + 384 + 384 + 768) ≈ 177 万，每层 SwiGLU 3 × 768 × 2432 ≈ 560 万，8 层约 5900 万，加上 embedding 正好 6390 万。
  - Day 9 读代码时留意一个新东西：注意力里还有 `q_norm` 和 `k_norm`，在 RoPE 之前分别对 q、k 做 RMSNorm（QK-Norm，Qwen3 也用了）。想想它是为了解决什么问题。
- **第 4 题**：方向对，补具体的数：
  - **好处**：embedding 只有 6400 × 768 ≈ 490 万参数，占模型的 8%。如果用 Qwen 的 15 万词表，光 embedding 就有 1.17 亿参数，比 MiniMind 整个模型还大近一倍，小模型根本承受不起。另外，softmax 的输出维度小，lm_head 的计算也更少。
  - **坏处**：同一句话会被切成**更多的 token**。README 说中文约 1.5–1.7 个字符一个 token，而 Qwen 这类大词表通常能把很多常用词合成一个 token。token 越多，序列越长：同样的 `max_seq_len` 能装下的文字更少，生成同样长的回答也要多走几步。另外，很多不常见的词只能拆成单字甚至字节，模型要自己学会把它们拼回去。
- **第 5 题**：README 的数字对：单卡 3090，预训练约 1.21 小时，SFT 约 1.10 小时，合计约 2.3 小时、3 元。你的分析思路对，可以用一个常用的公式来估：**训练的计算量 ≈ 6 × 参数量 × token 数**（前向 2 倍，反向 4 倍）。
  - token 数：`pretrain_t2t_mini.jsonl` 有 1.24 GB，中文 UTF-8 每个字 3 字节，再按 1.6 个字符一个 token 粗算，大约 2.6 亿个 token。
  - 计算量：6 × 6400 万 × 2.6 亿 ≈ 1.0 × 10¹⁷ 次浮点运算。
  - 3090 的 bf16 峰值约 71 TFLOPS，小模型的利用率（MFU）一般只有 30% 左右，算下来约 80 分钟，和 README 的 1.21 小时对得上。
  - A800 实测 244 TFLOPS，同样按 30% 的利用率，预训练约 **20–25 分钟**，加上 SFT 不到 1 小时。实际可能更慢：模型越小，数据加载、Python 开销这些和 GPU 算力无关的部分占比越大，GPU 越难跑满。Day 10 跑完可以对照一下。
- **第 6 题**：GRPO 的理解对：去掉 critic，用同一个问题采样出的一组回答的平均奖励作为基线。Agent 部分也对。再把它和主项目对上：`train_agent.py` 做的就是我们阶段 3 要做的事，让模型在多轮对话中调用工具，根据最终答案是否正确拿奖励，用 GRPO 一类的算法更新。区别在于：MiniMind 是 6400 万参数的小模型，代码是自己写的；我们会用 1.5B 的 Qwen 和 verl 框架。它的 rollout 和工具调用的实现，以后可以当参考。

## 今天卡住的地方

## 明天要补的

- Day 9：精读 `model/model_minimind.py`，对照 Day 5、Day 6 的笔记。
