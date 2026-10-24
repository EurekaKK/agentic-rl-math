# Day 11：读 SFT 脚本，跑 SFT

## 已经准备好的（不用你做）

- **启动脚本** `scripts/sft_minimind.sh`：和 Day 10 的预训练脚本一样，只是换成 `train_full_sft.py` 和 SFT 数据。多处理了一个坑：`init_model` 读起点权重（`--from_weight pretrain`）时，用的是写死的 `../out/pretrain_768.pth`，不看 `--save_dir`。脚本给 `../out` 也加了软链接，指向服务器的 `checkpoints/eureka/llm/minimind/out/`，那里有 Day 10 的权重。
- **冒烟测试**：在 A800 上用默认参数跑了 4 分钟，从 `pretrain_768.pth` 出发，没有报错。一开始 loss 约 2.1，2700 步时约 1.9。数据有 905718 条，batch 16，一个 epoch 56608 步，**约 78 分钟**，默认 2 个 epoch，共约 2.6 小时。冒烟测试没有保存权重。
- **本地环境**：给 `.venv` 装了 `datasets==3.6.0`，和服务器同版本。本地现在可以直接 `import` MiniMind 的 `SFTDataset`。
- **数据和权重**：SFT 数据的前 2000 行在 `data/sft_sample2k.jsonl`；Day 10 的预训练权重拉到了 `checkpoints/minimind/pretrain_768.pth`。这两个目录都在 `.gitignore` 里。
- **练习骨架**：`learn/day11_sft/lab.py`，4 个函数待写。

## 今天你要做的

### 第一步：启动 SFT（5 分钟）

**已完成**（Claude 代跑）：tmux 会话 `day11-sft`，2026-10-24 11:59 开始，14:41 结束，2 个 epoch 共 113216 步，没有报错。最后 2000 步平均 loss 1.54。权重在服务器 `/home/zhangke/checkpoints/eureka/llm/minimind/out/full_sft_768.pth`，已拉回本地 `checkpoints/minimind/`；日志在 `/home/zhangke/experiments/eureka/llm/logs/day11-sft.log`。

SFT 要跑 2.6 小时，先启动，边跑边读代码。同步代码 → 看 GPU 有没有人在用 → 在 tmux 里启动：

```bash
rsync -avP --exclude '.git' --exclude '__pycache__' --exclude '.venv' --exclude 'data' --exclude 'checkpoints' /Users/eureka/codes/llm/ THZ:/home/zhangke/workspace/eureka/repos/llm/
```

```bash
ssh THZ "nvidia-smi"
```

```bash
ssh THZ "cd /home/zhangke/workspace/eureka/repos/llm && tmux new -d -s day11-sft '/home/zhangke/.local/bin/micromamba run -n llm bash scripts/sft_minimind.sh 2>&1 | tee /home/zhangke/experiments/eureka/llm/logs/day11-sft.log'"
```

```bash
ssh THZ "tail -n 5 /home/zhangke/experiments/eureka/llm/logs/day11-sft.log"
```

跑完以后，把 SFT 权重拉回本地，练习 4 要用：

```bash
rsync -avP THZ:/home/zhangke/checkpoints/eureka/llm/minimind/out/full_sft_768.pth /Users/eureka/codes/llm/checkpoints/minimind/
```

### 第二步：读代码（约 45 分钟）

| 顺序 | 文件和行号 | 内容 | 对照 |
|---|---|---|---|
| 1 | `trainer/train_full_sft.py` | 和 `train_pretrain.py` 对比，只看不同的地方：`diff trainer/train_pretrain.py trainer/train_full_sft.py` | Day 10 |
| 2 | `model/tokenizer_config.json` 里的 `chat_template` | Jinja 模板：一组 messages 怎么变成一个字符串。**tools 和 tool_calls 的分支先跳过**，看 system、user、assistant 三种角色，还有最后的 `add_generation_prompt` | |
| 3 | `dataset/lm_dataset.py` 9–38 | `pre_processing_chat`、`post_processing_chat`：随机加 system prompt、随机去掉空的 `<think>` | |
| 4 | `dataset/lm_dataset.py` 61–122 | **`SFTDataset`（今天的重点）**：`create_chat_prompt` 套模板，`generate_labels` 生成只对 assistant 算 loss 的 labels | Day 9 第 7 题的 `-100`，Day 10 第 1 题的 pad 和 eos |
| 5 | `eval_llm.py` 13–90 | 测试时怎么构造输入：预训练模型和 SFT 模型的输入有什么不同 | |

读 `SFTDataset` 时，第 117–121 行有一段被注释掉的调试打印，可以在本地取消注释，跑一条样本看看每个位置的输入、目标和 label。

### 第三步：写练习（约 45 分钟）

完成 `learn/day11_sft/lab.py` 里的 4 个函数，然后运行：

```bash
.venv/bin/python learn/day11_sft/lab.py
```

1. 自己写 assistant mask，在 2000 条样本上和 `generate_labels` 逐条对比
2. 把 mask 画出来：算 loss 的部分用【】括起来，看清楚哪些 token 在学
3. 统计：有多少位置在算 loss、多少是 pad、多少样本被截断
4. 生成对比：预训练模型和 SFT 模型 × 套不套 chat template，一共 4 种组合。SFT 跑完、权重拉回来以前，只能看到预训练模型的 2 种

### 第四步：回答问题（约 25 分钟）

回答直接写在每道题下面。

1. **chat template**：
   - 把下面这段对话套上模板，手写出得到的字符串：system「你是一个助手」，user「1+1=?」，assistant「2」。`<|im_start|>`、`<|im_end|>` 分别是什么作用？

     <|im_start|>system\\n你是一个助手<|im_end|>\\n

     <|im_start|>user\\n1+1=？<|im_end|>\\n

     <|im_start|>assistant\\n2<|im_end|>\\n

     这两个特殊token就是用来标识一段文本的起始和结束，让模型能学到这种模式，推理的时候加上前面的部分imstart...，然后模型可以往下生成自己补imend结束

     **补充**：结构对，但**漏了一段**。assistant 的内容前面，模板固定会加一段 `<think>…</think>`，没有思考过程时就是空的。实际渲染出来是：

     ```
     <|im_start|>system\n你是一个助手<|im_end|>\n<|im_start|>user\n1+1=?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n2<|im_end|>\n
     ```

     另外两个小地方：笔记里的 `\\n` 应该是 `\n`，换行在字符串里只占一个字符；整段其实是一个连在一起的字符串，中间没有空行。
     - **作用**：`<|im_start|>角色\n` 标出一条消息从哪里开始、是谁说的；`<|im_end|>` 标出这条消息到哪里结束。对模型来说，`<|im_end|>` 就是「我说完了」，生成时一输出它，推理代码就停下来。两者都是特殊 token，正常文本永远切不出它们，所以不会和内容混淆。

   - 推理时 `add_generation_prompt=True`，字符串最后会多出一段什么？为什么要多加这一段？里面那个空的 `<think>\n\n</think>` 是干什么的？

     <|im_start|>assistant\n<think>\n\n</think>\n\n；让模型明确现在是在生成assistant内容，推理模式用到think块，空的标识不需要推理

     **补充**：对。再说具体一点：
     - **为什么要加 `<|im_start|>assistant\n`**：SFT 时，模型学的是「在 `<|im_start|>assistant\n` 后面写回答」。推理时把这一段提前写好，模型的第一个 token 就会直接是回答的开头。不加的话，模型在 `<|im_end|>\n` 后面得自己决定下一条消息是谁说的，它可能生成 `<|im_start|>user`，替用户接着提问，自己跟自己对话。
     - **空的 `<think>\n\n</think>\n\n`** 就是「思考过程为空，直接回答」，也就是非思考模式。训练数据里没有思考过程的回答，前面都是这个空块，所以模型见到它，就知道该直接写答案了。
     - **`open_thinking=True` 时只加 `<think>\n`**：think 打开了没关上，模型就会先写思考过程，自己写出 `</think>`，然后再回答。
     - 这种「替模型先写好回答的开头」的技巧叫 **prefill**。阶段 2 让模型按固定格式输出时也可以用。

   - 注意 tokenizer 的 `eos_token` 就是 `<|im_end|>`。结合练习 4，为什么预训练模型不套模板也会在回答完后输出 `<|im_end|>`？

     因为预训练的数据里开头和结尾也有im_start和im_end，模型已经学习到了要在末尾输出imend

     **补充**：结论对，但原因要说准确：预训练的**原始文本**里没有这两个 token（我查了样本，2000 行里一个都没有）。它们是 `PretrainDataset` 第 53 行加上去的：每条文本前面加 `bos_token`，后面加 `eos_token`。而这个 tokenizer 的 `bos_token` 正好就是 `<|im_start|>`，`eos_token` 就是 `<|im_end|>`。所以预训练时，模型在每篇文章的末尾都学过一次「输出 `<|im_end|>`」，这也是 Day 10 要求 pad 和 eos 必须不同的原因。

2. **loss mask**：
   - 看练习 2 的输出：哪些 token 算 loss，哪些不算？`<|im_start|>assistant\n` 算吗？`<|im_end|>\n` 算吗？

     【你好！<|im_end|>\\n】这部分算，其他不算，这个不算，这个算，因为推理的时候模型生成就是这部分，其他部分不需要生成，自然就不需要loss来训练了

     **补充**：对。还有一处可以注意到：回答里的 `<think>…</think>` 也在【】里，模型连「怎么思考」也在学。

   - 为什么 `<|im_end|>` 一定要算 loss？（提示：Day 10 第 1 题第 2 问。）

     因为结束是有明确的语义信息的，回答到什么时候输出结束符生成模型的一个重要性能区别；所以就需要loss学习什么时候应该输出end

     **补充**：对。说得更直接一点：`<|im_end|>` 不算 loss，模型就从来没被要求过「回答完了要停」，推理时会一直写下去，直到撞上 `max_new_tokens`。练习 4 里套模板的预训练模型就是这样，满屏 `square` 停不下来。

   - 为什么不对 user 的部分算 loss？如果 user 部分也算，模型会学到什么不想要的东西？

     user一整部分都是输入，如果user部分也算，模型会学到问题怎么写，而不是答案怎么写，那就可能出现刚刚预训练模型续写出现的北京天气怎么样，而不是回答北京的情况

     **补充**：主要意思对：模型会去学「怎么提问」。具体的风险是：一轮回答结束后，模型可能接着生成 `<|im_start|>user\n…`，替用户编下一个问题，自问自答。另外两个理由：
     - user 的部分推理时由用户给出，模型不需要会生成它，在上面算 loss 是浪费；
     - 用户的提问质量参差不齐，有错字、有奇怪的格式，不值得模仿。

     「北京天气」那个现象的原因不太一样：那是因为没有模板，模型分不清你是在提问，还是写了半句话让它接。

   - 多轮对话里，每一轮 assistant 的回答都算 loss，还是只算最后一轮？这样做有什么好处？

     sftdataset实现的是所有`<|im_start|>assistant\n`后面到end的都算loss，因为多轮回答每一轮的输出都有意义啊，只训练最后一轮不就丢失一个任务完成的中间过程了吗

     **补充**：对。还有一个**效率**上的好处：一条 5 轮的对话，一次前向就能把 5 轮回答都训练到。如果只算最后一轮，就得把它拆成 5 条样本（只到第 1 轮、只到第 2 轮……），前面的部分要反复计算好几遍。因为是因果注意力，第 k 轮的回答只能看到它前面的内容，所以一次算完和拆开算，每一轮的 loss 是一样的。

3. **`generate_labels` 的实现**：
   - 它是在 **token 编号**里找 `<|im_start|>assistant\n` 这一段，不是在字符串里找。为什么？在字符串里找到位置以后，要换算成 token 的位置，会遇到什么麻烦？

     token和labels是一一对应的啊，你如果通过字符串找到位置，具体对应token的什么位置还是要整个tokenize之后才知道

     **补充**：对。具体麻烦在两处：
     - **BPE 合并会跨过边界**：同一段字符串，单独 tokenize 和放在上下文里 tokenize，可能切得不一样。比如 `\n\n` 有可能被合成一个 token，字符位置和 token 位置就对不上了。
     - **一个 token 对应好几个字符**（一个汉字可能是好几个 token，`assistant` 被切成了 3 个），要换算就得用 tokenizer 的 `offset_mapping`，记录每个 token 对应原文的哪几个字符，很麻烦。

     在 token 编号里直接找，就没有这些问题。这里能放心地找，还因为 `<|im_start|>` 是特殊 token，它前后一定是 token 的边界，不会和别的字符合并。

   - 回答被截断时（练习 3 里有多少样本被截断？），labels 会标到哪里？这种样本还有用吗？

     截断就标到末尾，肯定有用啊，还是能学到知识的

     **补充**：对，练习 3 里有 21.4% 的样本被截断。再细一点：这种样本的最后一轮没有 `<|im_end|>`，模型能学到前面的回答内容，但学不到「这里该停」。它不算错误信号，因为并没有教模型「不要停」。但如果截断的样本太多，模型见到的完整结尾就少了。实际做法是把 `max_seq_len` 调大，或者在数据处理阶段丢掉超长的样本。

   - 如果一个 batch 里所有样本的 labels 都是 -100，`cross_entropy` 会返回什么？练习 3 的 `no_loss_ratio` 是多少？什么情况下它会变大？

     0吧，练习三的打印出来是0.0%，max_token变小或者system prompt， user输入变长就可能一个样本全是-100

     **补充**：**不是 0，是 nan**。`reduction='mean'` 等于「有效 token 的 loss 之和 ÷ 有效 token 数」，全是 -100 时就是 0 / 0。我实测过：`F.cross_entropy(logits, 全是 -100 的 labels)` 返回 `tensor(nan)`。
     - **后果**：loss 是 nan → 梯度全是 nan → 梯度裁剪也救不了 → AdamW 一更新，所有参数都变成 nan，后面的训练全毁了。bf16 下没有 GradScaler 帮你跳过这一步。
     - **只是个别样本没有有效 token 就没事**，它只是在这个 batch 里不贡献 loss。只有**整个 batch** 都没有时才会出 nan。batch 是 16，这里的 `no_loss_ratio` 是 0%，基本不可能碰到。
     - 什么时候会变大，你说得对：`max_seq_len` 太小，或者 system prompt、user 输入很长，assistant 的回答整个被截掉了。阶段 2、3 里工具说明很长的话，就要注意这一点。

4. **超参数**：SFT 和预训练的超参数有哪些不同？学习率小了多少倍？为什么 SFT 要用这么小的学习率？（提示：起点是什么？学习率太大会把什么破坏掉？）

   主要变的就是batch_size learning_rate accumulation_steps和max_seq_len，学习率小了5倍，因为sft做的是微调啊，不能破坏预训练学习到的全面知识

   **补充**：原因对，但**倍数算错了**：5e-4 → 1e-5 是 **50 倍**，不是 5 倍。完整的对比：

   | 参数 | 预训练 | SFT |
   |---|---|---|
   | `from_weight` | none（随机初始化） | pretrain |
   | `learning_rate` | 5e-4 | **1e-5**（小 50 倍） |
   | `batch_size` × `accumulation_steps` | 32 × 8 = 256 | 16 × 1 = 16 |
   | `max_seq_len` | 340 | 768（对话加思考过程更长） |
   | 数据 | 127 万条纯文本 | 90.6 万条对话 |

   学习率太大，会把预训练学到的知识冲掉，这叫**灾难性遗忘**（catastrophic forgetting）。SFT 的数据量小、分布窄，模型很快就能把 loss 降下来，但代价可能是忘掉别的东西。而且 SFT 要学的主要是「格式和说话方式」，不需要大幅改动权重。

5. **数据处理里的随机性**：`pre_processing_chat` 以 20% 的概率加一条随机的 system prompt，`post_processing_chat` 以 80% 的概率去掉空的 `<think>`。为什么要加这些随机性？如果所有样本都不带 system prompt，用户部署时加了 system prompt 会怎样？

   随机system prompt主要就是为了适应输入有和没有system prompt的两种情况；然后去掉空的think我就不清楚目的了，感觉也是为了适配有的推理模式不开思考模式就不加think块？

   **补充**：两个猜测都对。展开说：
   - **system prompt**：如果训练时从来不带 system prompt，部署时用户一加，模型面对的就是一种没见过的输入格式（分布偏移）。轻则忽略 system prompt 里的要求，重则回答质量下降，就像练习 4 里预训练模型套上模板以后一样。20% 带、80% 不带，两种情况模型都见过。
   - **空的 think**：模板对每条 assistant 消息都会加 `<think>…</think>`，所以没有思考过程的回答，前面都是一个空块。80% 去掉、20% 保留，就是让模型两种写法都见过：推理时用官方模板（带空块），或者别的框架只给了 `<|im_start|>assistant\n`（不带空块），模型都能直接回答。
   - 这类做法统称**数据增强**：让训练数据覆盖推理时可能出现的各种格式，提高模型的鲁棒性。

6. **loss**：SFT 一开始的 loss 约 2.1，比 Day 10 预训练最后的 1.87 还高。是 SFT 把模型训坏了吗？两个 loss 能直接比较吗？SFT 跑完以后，最终 loss 是多少？

   不是，因为sft的数据分布相比预训练变了，多了很多特殊token，问答范式，思考模式等等内容；跑完是1.54

   **补充**：对，SFT 没有把模型训坏，两个 loss 不能直接比。原因有三层：
   - **数据分布不同**：预训练模型从没见过 `<|im_start|>user\n…<|im_start|>assistant\n<think>` 这种格式。刚开始 SFT 时，模型在模板的位置上猜得很差，这部分 loss 很高。
   - **算 loss 的 token 不同**：SFT 只算 assistant 的回答（练习 3：占 69.9% 的位置），预训练算的是所有文本。两边的分母根本不是同一批 token。
   - **序列长度不同**：340 对 768。

   **判断有没有训坏**，要在**同一份数据**上比较，或者直接看生成效果：练习 4 里，SFT 模型讲「天空为什么是蓝的」，和预训练模型一样靠谱，知识没丢。

   loss 的数字：第 100 步 2.10；epoch 1 结束时，最后 2000 步的平均是 1.59；epoch 2 结束时是 **1.54**。前几百步降得最快，因为格式最好学；后面就降得很慢了。

7. **生成对比**（练习 4）：
   - 预训练模型不套模板时，回答得怎么样？套上模板以后呢？为什么套上模板反而更差

     不套模板还行，也能往下续写，但是套上模板可能会输出乱码，应为模板里有很多预训练没见过的token，模型自然不知道应该怎么预测下一个token

     **补充**：方向对，说得更准确一点：模板里的 token **单独看都见过**。`<|im_start|>`、`<|im_end|>` 是预训练时的 bos 和 eos，`user`、`assistant`、`<think>` 也都在词表里。没见过的是**这种组合和位置**：预训练时，`<|im_start|>` 只出现在文章开头，`<|im_end|>` 只出现在文章结尾，从来没有过「`<|im_end|>` 后面紧跟 `<|im_start|>assistant\n<think>`」这种情况。对模型来说，这是完全陌生的上下文，只能根据零碎的线索瞎猜，所以输出的是 `square`、URL、一串换行。这就是**分布偏移**。

   - SFT 模型套模板和不套模板各是什么表现？

     套版本更符合sft训练数据的问答模式，不套模板可能又变成简单的续写

     **补充**：对。具体的表现：
     - **套模板**：直接回答，回答完输出 `<|im_end|>` 停下来；问到「特长」会说「由jingyaogong创建的高效小参数AI模型」，这种自我认知来自 SFT 数据（练习 2 的样本 0 就是这类数据）。
     - **不套模板**：还是在续写，「天空」那条先补一个「？」，「北京」那条续写成「的故宫博物院」。但续写的内容也带上了 SFT 的口吻，比如自报家门。

     所以模板就是一个「开关」：套上它，模型进入「助手回答问题」的模式。阶段 2 用 vLLM 评测 Qwen 时，**一定要用模型自己的 chat template**，用错模板，准确率会明显下降。

   - 用一句话总结：SFT 主要教会了模型什么？知识主要是在哪个阶段学到的？

     交互如何进行问答，如何思考，如何识别system prompt，user输入等等

     **补充**：前半句对，**后半句没答**：知识主要是在**预训练**阶段学到的。证据就在练习 4：讲天空和北京的内容，SFT 前后没有明显变多，SFT 模型「北京」那条还编造了历史。SFT 只用了很少的计算量，主要学的是**格式和说话方式**：对话模板、什么时候停、要不要思考、以什么身份说话。

     这个观点有个名字，叫「**表面对齐假说**」（Superficial Alignment Hypothesis），出自 LIMA 论文（2023）：只用 1000 条精选数据做 SFT，就能得到不错的对话模型，因为能力在预训练时已经有了，SFT 只是把它「激活」成对话的形式。面试常问：「SFT 能给模型注入新知识吗？」能注入一点，但效率低，还容易让模型学会一本正经地编造（幻觉），这也是 RL 阶段要解决的问题之一。

8. **和主项目的联系**：阶段 3 的多轮工具调用 RL 里，一条轨迹包含 system prompt、题目、模型的思考和代码、**工具返回的执行结果**、模型的最终答案。哪些部分该算 loss，哪些不该？看 chat template 里 `role == "tool"` 的分支，工具结果被包在哪个角色里？按 `generate_labels` 的规则，它会被 mask 掉吗？

   按照我的理解，RL的过程思考、代码、工具返回和最终答案都应该算loss优化，但是RL默认是只看最终得到的稀疏reward的，具体怎么做还不是很清楚；工具结果包在tool_response里，按照generate_labels，它还只给consistant的内容加loss，其他都mask掉了，那工具调用怎么学习的

   **补充**：这道题有两个误解，要重点理解，阶段 3 的 Day 33 就是检查这件事。

   **1. 工具调用本身是 assistant 生成的，会算 loss；被 mask 掉的只是工具返回的结果。** 我用今天的 `render_mask` 渲染了一条带工具调用的对话（【】里算 loss）：

   ```
   <|im_start|>user\n算 37*43<|im_end|>\n<|im_start|>assistant\n【<think>\n\n</think>\n\n我用工具算一下。
   <tool_call>\n{"name": "python", "arguments": {"code": "print(37*43)"}}\n</tool_call><|im_end|>\n】
   <|im_start|>user\n<tool_response>\n1591\n</tool_response><|im_end|>\n
   <|im_start|>assistant\n【<think>\n\n</think>\n\n答案是 1591。<|im_end|>\n】
   ```

   - `<tool_call>…</tool_call>` 写在 **assistant** 的消息里，在【】中，**算 loss**。模型就是这样学会「什么时候调用工具、参数怎么写」的。
   - 模板里 `role == "tool"` 的分支，会把工具结果包成 **`<|im_start|>user\n<tool_response>…</tool_response><|im_end|>`**，也就是放在一条 **user** 消息里。按 `generate_labels` 的规则，它在 assistant 段外面，**自动被 mask 掉了**。

   **2. RL 里同样只对模型生成的 token 算 loss，工具结果不算。** 工具返回的 `1591` 是 Python 算出来的，不是模型的决策。对它算 loss，等于让模型学着「预测」执行结果：
   - 这些 token 的概率和策略无关，算它们的梯度是噪声；
   - 更糟的是，模型可能学会**自己编造工具结果**，不去真的调用工具。

   **稀疏 reward 怎么分到每个 token 上**：GRPO 对一整条轨迹算一个 advantage（这条轨迹的 reward 比同组其他轨迹好多少），然后把**同一个 advantage 乘到这条轨迹里每个由模型生成的 token 上**。思考、代码、最终答案都会得到梯度；工具结果和题目的 loss mask 是 0，不参与。所以 RL 的 loss 写出来和 SFT 很像：每个 token 的 log 概率乘上一个权重，再乘上 loss mask。SFT 里这个权重恒为 1，RL 里它是 advantage。Day 18 推导 GRPO 时会细讲。

## 今天卡住的地方

- **chat template 的 Jinja 语法**：`{{ }}` 是输出，`{% %}` 是控制流，`-` 吃掉空白，所以结果里的换行只来自字符串里写明的 `'\n'`。每条消息是 `<|im_start|>角色\n内容<|im_end|>\n`，assistant 的内容前面固定带一段 `<think>…</think>`，推理时再补上 `<|im_start|>assistant\n`（prefill）。
- **`\\n` 和 `\n`**：从 docstring 里抄来的 `"\\n"` 是反斜杠加字母 n，不是换行，切出来的 token 完全不同。
- **画 mask 要看 labels**：可视化要读已经算好的 labels，不能把找边界的逻辑再写一遍，否则 labels 本身有 bug 也发现不了。pad 只补在末尾，截到第一个 pad 就行。
- **全是 -100 时 cross_entropy 是 nan，不是 0**（0 / 0）。整个 batch 都没有有效 token 时，nan 会污染所有参数。
- **SFT 学的是格式，知识来自预训练**（表面对齐假说）。预训练模型套模板会崩，是因为模板里 token 的组合和位置是分布外的，而不是 token 本身没见过。
- **工具调用和工具结果要分开看**：`<tool_call>` 在 assistant 消息里，要算 loss；工具结果被模板包进 user 消息，被 mask 掉。RL 里同样只对模型生成的 token 算 loss，稀疏 reward 通过 advantage 分给轨迹里每个生成的 token。
- **RL 的核心就是 REINFORCE**：loss = −R × log π，相当于 SFT 的每个 token 乘上一个系数。两个本质区别：数据是模型自己采样的；系数可以为负，能压低差回答的概率。PPO、GRPO 加的东西都是在修补朴素版本：减基线得到 advantage（GRPO 用组内均值和标准差），重要性比率加 clip 以便复用样本，KL 惩罚防止偏离参考模型。Day 18 细推。

## 明天要补的

- Day 12：读 LoRA 实现（低秩分解、只训练 A、B 矩阵、合并权重），从今天的 `full_sft_768.pth` 出发跑一次 LoRA，算出可训练参数的占比。
