# Day 10：读预训练脚本，启动预训练

## 已经准备好的（不用你做）

- **启动脚本** `scripts/pretrain_minimind.sh`：进到 `trainer/` 目录（脚本里的路径都是相对它写的，tokenizer 在 `../model`），把数据路径指向服务器的数据集目录，权重存到 `/home/zhangke/checkpoints/eureka/llm/minimind/out/`。续训用的 checkpoint 在代码里写死成 `../checkpoints`，脚本用软链接把它指到 `.../minimind/resume/`，这样大文件不会落进代码目录。其余参数原样传给 `train_pretrain.py`。
- **冒烟测试**：在 A800 上用默认参数跑了 5 分钟，2800 步时 loss 降到 3.2 左右，没有报错。一个 epoch 39695 步，**约 47 分钟**，默认 2 个 epoch，共约 1.5 小时。冒烟测试没有保存任何权重。
- **数据样本**：把预训练数据的前 2000 行下载到本地 `data/pretrain_sample2k.jsonl`，练习 4 用（`data/` 不进仓库）。
- **练习骨架**：`learn/day10_pretrain/lab.py`，5 个函数待写。

## 今天你要做的

### 第一步：启动预训练（5 分钟）

**已完成**（Claude 代跑）：tmux 会话 `day10-pretrain`，2026-10-23 11:59 开始，13:36 结束，2 个 epoch 共 79390 步，没有报错。最后一步 loss 1.65（单步值，波动大，看曲线为准）。权重在服务器 `/home/zhangke/checkpoints/eureka/llm/minimind/out/pretrain_768.pth`（132 MB），续训 checkpoint 在同级的 `resume/`，日志在 `/home/zhangke/experiments/eureka/llm/logs/day10-pretrain.log`。下面是启动时用的命令，以后自己跑实验照着做：先同步代码，再看 GPU 有没有人在用，然后在 tmux 里启动：

```bash
rsync -avP --exclude '.git' --exclude '__pycache__' --exclude '.venv' /Users/eureka/codes/llm/ THZ:/home/zhangke/workspace/eureka/repos/llm/
```

```bash
ssh THZ "nvidia-smi"
```

```bash
ssh THZ "cd /home/zhangke/workspace/eureka/repos/llm && tmux new -d -s day10-pretrain '/home/zhangke/.local/bin/micromamba run -n llm bash scripts/pretrain_minimind.sh 2>&1 | tee /home/zhangke/experiments/eureka/llm/logs/day10-pretrain.log'"
```

隔一会儿看一眼日志：

```bash
ssh THZ "tail -n 5 /home/zhangke/experiments/eureka/llm/logs/day10-pretrain.log"
```

想看实时输出可以 `ssh THZ` 后 `tmux attach -t day10-pretrain`，按 `Ctrl-b` 再按 `d` 退出（训练不会停）。**不要按 `Ctrl-c`**，那会把训练停掉。

### 第二步：读代码（约 50 分钟）

| 顺序 | 文件和行号 | 内容 | 对照 |
|---|---|---|---|
| 1 | `dataset/lm_dataset.py` 40–58 | `PretrainDataset`：一条样本怎么变成 `input_ids`、`labels` | Day 9 第 7 题的错位和 `-100` |
| 2 | `trainer/train_pretrain.py` 74–99 | 命令行参数和默认值 | |
| 3 | `train_pretrain.py` 101–146 | 初始化：混合精度 `autocast`、`GradScaler`、AdamW、续训。DDP（`dist.`、`DistributedSampler`）我们只有一张卡，跳过 | Day 2 的训练循环 |
| 4 | `trainer/trainer_utils.py` 42–43 | `get_lr`：学习率调度 | |
| 5 | `train_pretrain.py` 24–47 | **训练循环（今天的重点）**：改学习率 → 前向 → loss 除以累积步数 → backward → 每 8 步做一次 unscale、梯度裁剪、step、清梯度 | Day 4 的训练循环 |
| 6 | `train_pretrain.py` 49–68，`trainer_utils.py` 65–118 | 打日志、存权重：`out/` 里的权重和 `resume/` 里的续训 checkpoint 有什么不同 | |
| 7 | `train_pretrain.py` 148–159，`trainer_utils.py` 136–159 | 每个 epoch 怎么打乱数据；续训时 `SkipBatchSampler` 怎么跳过已经训过的 batch | |

读到第 5 部分时，在纸上把一个「累积窗口」（8 个 micro-batch）里每一行代码执行了几次写出来。

### 第三步：写练习（约 40 分钟）

完成 `learn/day10_pretrain/lab.py` 里的 5 个函数，然后运行：

```bash
.venv/bin/python learn/day10_pretrain/lab.py
```

1. 学习率：凭印象重写 `get_lr`，再写一个带 warmup 的余弦调度，画图对比
2. 梯度累积：验证「切成 4 份、每份 loss 除以 4」和整个 batch 一次算的梯度一样；再看有 pad 时还一样吗
3. bf16 和 fp16：比较最大值、很小的梯度会不会变成 0、精度
4. padding 和 packing：算 MiniMind 的做法浪费了多少 token，再自己实现 packing
5. MFU：用实测的训练速度，估算 GPU 算力利用率

### 第四步：回答问题（约 20 分钟）

回答直接写在每道题下面；「补充」是 Claude 的 review。

1. **数据**：
   - `PretrainDataset` 每条样本单独 pad 到 340，这叫 padding；把样本首尾相接再切块叫 packing。练习 4 里，padding 的有效 token 占比是多少？packing 更省算力，但有什么副作用？（提示：一块里拼了两篇不相关的文章，因果注意力会让后一篇看到什么？）

     练习4里padding的有效token只占58.2%，packing更省算力，但是会让后面的token看到前面不属于同一条样本的内容

     **补充**：对。再补两点：
     - **怎么解决**：把因果 mask 改成「块对角」的，每篇文档只能看到自己内部的 token（document mask），同时每篇文档的位置编号从 0 重新开始。工程上用 FlashAttention 的变长接口（`flash_attn_varlen_func`，传入每篇文档的起止位置），不用真的构造 T × T 的 mask。
     - **实际影响**：GPT-3、LLaMA 1/2 的预训练都是直接 packing、用 eos 分隔，不加 document mask，效果也没明显变差，因为模型能学会「看到 eos 就别再参考前文」。LLaMA 3 开始才加了 document mask。到了 SFT 和 RL 阶段，样本之间串了上下文会更麻烦，一般都会处理。
     - MiniMind 用 padding，是为了代码简单、一行就是一条完整的样本，代价是浪费 42% 的算力，还截断了 14.8% 的样本。

   - 第 57 行把 pad 位置的 label 设成 -100。这个 tokenizer 的 pad（编号 0）和 eos（编号 2）是不同的 token。如果像有些模型那样 pad 就用 eos，这一行会带来什么问题？

     不是很懂，我能理解的就是eos本身是有语义的，所以pad用eos包括label填充更多的eos，会使得模型对于eos的认识出现偏差

     **补充**：方向反了。pad 位置的 label 都是 -100，不参与 loss，所以不存在「填了更多 eos 让模型学偏」的问题。真正的问题是：第 57 行按 **token 的值**判断哪里是 pad，`labels[input_ids == pad_token_id] = -100`。如果 pad 和 eos 是同一个编号，**样本末尾那个真正的 eos 也会被设成 -100**。这样模型从来没被要求在文章结束时输出 eos，**就学不会停下来**，生成时会一直写下去，直到撞上最大长度。
     - 正确的做法是按**位置**判断，只把真实内容之后的位置设成 -100（比如用 attention_mask，或者记下每条样本的真实长度），不要按 token 的值。
     - 这是微调 LLaMA、Qwen 时的经典坑：很多教程写 `tokenizer.pad_token = tokenizer.eos_token`，再用 HF 默认的 collator，模型就不会停了。Day 11 读 SFT 数据集时可以看看 MiniMind 是怎么避开的。

2. **梯度累积**：
   - 第 36 行为什么要把 loss 除以 `accumulation_steps`？不除会怎样？

     因为是累计多个mini_batch才更新一次参数，grad每次loss.backward累加，一个batch的loss是取平均的，所以mini_batch的loss就要除steps才能保证最后累加的grad相等

     **补充**：对。不除的话，累加出来的梯度是 8 个梯度的**和**，是平均值的 8 倍。
     - 用 SGD 时，这相当于学习率放大了 8 倍。
     - 用 Adam 时影响小很多：Adam 用 m / √v 归一化，梯度整体乘 8，m 和 √v 也都乘 8，更新量基本不变。但还有**梯度裁剪**：梯度范数大了 8 倍，会被裁得更狠，`grad_clip=1.0` 的含义就变了。所以不除也能训，只是和「等效大 batch」不再等价，超参数也没法直接照搬。

   - 默认 `batch_size=32`、`accumulation_steps=8`，等效 batch 是多少条样本、最多多少个 token？两个 epoch 一共做了多少次 `optimizer.step()`？

     256条，最多是256*max_token_len这么多个token，一个epoch就是总样本数//256这么多次参数更新，两个就乘二咯

     **补充**：思路对，把数字算出来：
     - 最多 256 × 340 = **87040 个 token**。按练习 4 的 58.2%，实际有效的约 5 万个。
     - 每个 epoch 有 1270238 条样本，39695 个 micro-batch。39695 / 8 = 4961.875，最后不满 8 个的那个窗口，会被第 40 行的 `step == iters` 条件触发更新，所以要向上取整：每个 epoch **4962 次**，两个 epoch 共 **9924 次** `optimizer.step()`。用 `//` 会少算最后一次。
     - 对比一下：LLaMA 2 的 batch 是 400 万个 token。MiniMind 的 batch 小 50 倍，模型也小得多。

   - 练习 2 的 (b) 为什么不相等？哪种算法才是「对所有 token 平均」？（不用改，想清楚原因就行。）

     因为pad了很多，按照minimind的实现，加了ignore_index=-100会把target里等于-100的对应位置忽略掉，但是他还是对所有token求平均的吧，要开size_average才能对所有有效的token的loss求平均

     **补充**：这里有个误解。`cross_entropy(..., ignore_index=-100)` 默认的 `reduction='mean'`，**已经是只对有效 token 求平均**，分母是这个 micro-batch 里不等于 -100 的 token 数。`size_average` 是早就废弃的旧参数。问题不在一个 micro-batch 内部，而在 **micro-batch 之间**：
     - 第一个 micro-batch 是前 2 条样本，每条只有 4 个有效位置，错开一位以后各 3 个预测目标，共 **6 个有效 token**；其他 3 个 micro-batch 各有 2 × 31 = **62 个**。总共 6 + 186 = 192 个。
     - **方式 A**（整个 batch 一起平均）：每个 token 的权重都是 **1/192**。
     - **方式 B**（每个 micro-batch 先各自平均，再除以 4 相加）：第一个 micro-batch 里每个 token 的权重是 1/4 × 1/6 = **1/24**，是 A 的 8 倍；其他每个 token 是 1/4 × 1/62 = **1/248**。这是「平均数的平均」，不等于「整体平均」。
     - 所以 **A 才是对所有 token 平均**。要让梯度累积也做到这一点：每个 micro-batch 用 `reduction='sum'` 求和，再除以**整个累积窗口**的有效 token 总数，这需要先把 8 个 micro-batch 的有效 token 数数出来。
     - 对 MiniMind 的影响：短样本多的 micro-batch，每个 token 的权重被放大了。这个 bug 在 HuggingFace Trainer 里存在了好几年，2024 年 10 月才修复（loss 函数加了 `num_items_in_batch` 参数），面试可以讲。

   - 第 51 行日志里的 `loss` 是整个累积窗口的平均 loss 吗？

     不是，看代码就是这一个mini_batch的loss，前面除了acc_steps，这里乘上记录原来值

     **补充**：对。而且每 100 步才打一次，所以日志里的 loss 是「每 100 步抽一个 micro-batch」的值，曲线才会那么毛糙。更好的做法是把两次日志之间所有 micro-batch 的 loss 累加起来，打印平均值。

3. **混合精度**：
   - `autocast` 打开以后，模型的权重是什么类型？矩阵乘法用什么类型算？（可以在本地用 `torch.autocast("cpu", dtype=torch.bfloat16)` 包住一次前向，打印权重和 logits 的 dtype 看看。）

     权重的类型还是float32的，矩阵乘法可以临时复制一份bf16的参数计算提高效率

     **补充**：对。本地实测的完整结果：
     - 权重 fp32；线性层输入 fp32、输出 bf16；logits bf16；loss fp32，因为 `cross_entropy`、softmax 这类运算在 autocast 的「必须用 fp32」名单里；梯度 fp32，和权重的类型一致。
     - 这套做法叫「混合精度」：**fp32 存权重（master weights）、算更新，bf16 做矩阵乘法**。练习 3 里 bf16 算 1 + 0.001 = 1，如果权重也存成 bf16，小的更新会被直接吞掉。
     - 意外的发现：`MiniMindBlock` 第 196 行 `hidden_states += residual` 是原地加法，结果的类型跟左边的 bf16 走，所以从第一层的注意力之后，残差流就是 bf16 了。Megatron 专门有一个 `fp32_residual_connection` 开关来控制这一点。

   - 第 129 行 `GradScaler` 只在 fp16 时启用。结合练习 3，解释为什么 fp16 需要它、bf16 不需要。

     我都不知道这个东西是干嘛的，按照fp16的值范围，看上去应该是最大值太小了，需要放大一下范围

     **补充**：方向反了，fp16 的问题主要在**太小的数**，不是太大的数。看练习 3 的 `tiny_grad`：fp16 把 1e-8 变成了 **0**。fp16 只有 5 位指数，最小只能表示到约 6e-8，再小就**下溢**成 0，而训练后期很多梯度就是这个量级，变成 0 就等于没学。
     - **GradScaler 的做法**：backward 之前先把 loss 乘上一个大数 S（初始 65536），根据链式法则，所有梯度也都放大 S 倍，被「抬」进 fp16 能表示的范围；`optimizer.step()` 之前再除以 S，还原成真实的梯度。
     - **最大值 65504 的问题，体现在 S 为什么要动态调整**：S 太大，梯度会**上溢**成 inf。`scaler.step()` 发现梯度里有 inf 或 nan，就**跳过这一步更新**，并把 S 减半；连续若干步没溢出，再把 S 翻倍。
     - **bf16 不需要它**：bf16 有 8 位指数，和 fp32 一样，范围到 1e-38，1e-8 能正常表示（练习 3 里是 1.00117e-08）。bf16 的代价是尾数只有 7 位，精度差，这一点靠 fp32 的 master weights 来弥补。A800 支持 bf16，所以现在基本都用 bf16，不再用 fp16 加 GradScaler。

   - 第 41 行为什么一定要先 `unscale_` 再做梯度裁剪？

     因为loss scale了才backward的，那grad的值就是scale后的值，裁剪得对原值裁，所以得unscale回去

     **补充**：对。不 unscale 的话，梯度范数是真实值的 S 倍（比如 65536 倍），几乎每一步都会被裁到 1，阈值就失去意义了。bf16 下 scaler 是关闭的，`unscale_` 什么也不做。

4. **学习率和梯度裁剪**：
   - MiniMind 的学习率从多少开始、降到多少结束？有没有 warmup？大模型训练为什么一般要 warmup？

     5e-4，降到5e-5结束，看代码没看到warmup啊，不要一上来就是太大的学习率更新，保持训练的稳定性

     **补充**：对，没有 warmup。具体为什么开头不稳定：
     - **Adam 的二阶矩估计还没积累起来**：最开始几步 v 只是由一两个梯度估出来的，噪声很大。Adam 的更新量大约是 lr × m / √v，v 估偏小时，更新量会偏大，而且方向很乱。
     - **随机初始化时梯度又大又乱**：用最大学习率走这几步，可能把模型推到很差的区域，表现为 loss 突然飙升（loss spike），甚至变成 nan。
     - MiniMind 没 warmup 也训得很好：模型小、序列短，而且有梯度裁剪兜底。模型越大，越需要 warmup。

   - `clip_grad_norm_(..., 1.0)` 是把每个参数的梯度分别裁到 1，还是别的意思？

     这个参数是max_norm，应该是参数的梯度的norm超过1才裁到1

     **补充**：「超过才裁」对，但这个 norm 不是每个参数各算一个，而是把**所有参数**的梯度拼成一个大向量，算一个**全局** L2 范数：

     $$\text{total\_norm} = \sqrt{\textstyle\sum_{\text{所有参数}} \|g_p\|^2}$$

     如果 total_norm > 1，**所有**梯度都乘以同一个系数 1 / total_norm。这样梯度的**方向不变**，只是整体缩短。如果每个参数各自裁剪，各个参数的缩放比例不同，方向就变了。这个函数会返回裁剪前的 total_norm，很多训练框架会把它打进日志：梯度范数突然变大，往往是 loss spike 的前兆。

5. **存权重**：`out/pretrain_768.pth` 和 `resume/pretrain_768_resume.pth` 各存了什么？续训为什么要存优化器状态？AdamW 的优化器状态大约是模型参数的几倍大？

   out只保存网络模型的state_dict，而resume需要再保存optimizer，epoch，step等等，为了恢复到之前的状态而不是从头开始训练；这个不懂

   **补充**：前半对。和实际的文件大小对一下：
   - **`out/pretrain_768.pth`，137.7 MB**：只有模型的 state_dict，用 `.half()` 存成 fp16，每个参数 2 字节。参数是 63.9M，但 state_dict 里有 68.8M 个元素，因为 embedding 和 lm_head 共享权重，state_dict 里还是各存了一份（`.half()` 以后变成两个独立的张量），多了 6400 × 768 = 4.9M 个。68.8M × 2 字节 ≈ 131 MiB。
   - **`resume/..._resume.pth`，649 MB**：同样一份 fp16 模型（约 131 MiB），加上 AdamW 的状态（约 488 MiB），再加上 epoch、step、scaler 这些小东西。
   - **AdamW 的状态是参数的 2 倍**：每个参数都有一个一阶矩 m（梯度的滑动平均）和一个二阶矩 v（梯度平方的滑动平均），都是 fp32。63.9M × 2 × 4 字节 ≈ 488 MiB。
   - **为什么续训要存它**：m 和 v 是从开始到现在积累的历史统计量。不存的话，续训时 m、v 都从 0 开始，相当于在训练中途「重新开始」一次 Adam：前面几步 v 估得不准，更新量偏大，loss 会跳一下。这和第 4 题 warmup 是同一个原因。
   - **能扩展出一道面试高频题：全量训练每个参数要多少显存**？混合精度加 Adam，每个参数要 16 字节：fp32 权重 4、fp32 梯度 4、m 4、v 4（如果再存一份 bf16 权重，就是 ZeRO 论文里的 2 + 2 + 12 = 16 字节）。还没算激活值。所以全量训练 1.5B 的模型，光这部分就要约 24 GB。阶段 2 的 GRPO 要估显存时会用到。
   - MiniMind 的一个小瑕疵：resume 里的模型也是 `.half()` 存的。续训时读回来，fp32 的 master weights 已经被截成了 fp16 精度，和「从没中断过」不完全一样。

6. **看训练日志**：
   - 第一条日志的 loss 大约是多少？和 ln(6400) 比一比，为什么是这个数？

     8.89，应该跟ln(6400)接近，ln(6400)就是等概率随机选一个token算出的交叉熵损失

     **补充**：解释对。数字要区分清楚：8.89 是本地补算的**第 0 步**（随机初始化）的 loss；日志里**第一条**是第 100 步的 7.52。
     - **为什么略高于 ln(6400) = 8.76**：随机初始化的 logits 不完全是 0，概率分布有一点不均匀，而交叉熵在均匀分布时最小，所以略高一点。
     - **为什么 100 步就降到了 7.52**：模型最先学会的是**每个 token 本身出现的频率**（unigram），不用看上下文。在数据样本上算出的 unigram 熵是 **7.18**，也就是说，只学会「哪些 token 常见」，loss 就能降到 7.2 左右。第 100 步的 7.52 已经很接近这个值了。要降到 7.2 以下，就得开始利用上下文。
     - 实际训练里的检查方法：第 0 步的 loss 如果明显偏离 ln(词表大小)，往往说明初始化或者 loss 的计算有 bug。

   - 训练结束后，从日志里取出 loss，画一条训练曲线，保存成 `notes/figures/day10_loss.png`。最终 loss 大约是多少？

     弄好，最后大概是1.87

     **补充**：1.87 是 epoch 2 最后 2000 步的平均，epoch 1 结束时是 2.07。曲线见 `notes/figures/day10_loss.png`，脚本是 `learn/day10_pretrain/plot_loss.py`。
     - 前约 5000 步从 7.5 降到 3 以下，之后缓慢下降。epoch 2 一共只降了约 0.2。
     - epoch 2 开始的地方没有出现突然的下降，说明没有严重地死记训练数据。但没有验证集，没法严格判断。
     - 1.87 换算成困惑度是 e^1.87 ≈ 6.5，大约相当于每一步在 6.5 个候选 token 里犹豫。不同词表的模型之间不能直接比 loss，词表越小，每个 token 携带的信息越少，loss 天然越低。

7. **MFU**：练习 5 算出来的 MFU 是多少？Day 8 实测大矩阵乘法能跑到峰值的 78%，为什么 MiniMind 预训练只有这么点？说出你能想到的原因。（提示：Day 9 讲过的「搬数据」和「算」哪个是瓶颈；矩阵有多大；6ND 公式漏算了什么。）

   18.8%；前面说过把需要用到的参数分块搬到GPU片上存储是瓶颈；矩阵你指的是哪个矩阵；6ND漏算了搬数据的部分

   **补充**：「搬数据是瓶颈」方向对，但说得不够具体；6ND 那一条理解错了。逐条说：
   - **「矩阵有多大」指的是每次矩阵乘法的尺寸**。Day 8 测的是很大的方阵乘法，计算量远大于搬运量，Tensor Core 能一直忙着。MiniMind 的权重只有 768 × 768、768 × 2432 这么大，每次矩阵乘法算得很快，GPU 有相当一部分时间花在启动 kernel、搬数据上。矩阵越小，「算」和「搬」的比值（算术强度）越低，越接近 memory-bound。
   - **6ND 只统计了权重矩阵乘法的计算量**。下面这些不在 6N 里，但都要花时间：RMSNorm、RoPE、SiLU、残差相加、softmax、dropout 这些逐元素运算，每个都要把整个激活张量从 HBM 读一遍、写一遍，计算很少，几乎纯粹在搬数据；再加上数据加载、Python 循环、每 8 步一次的 AdamW 更新（也是逐元素运算）。模型越小，这部分占的时间比例越高。
   - **6ND 漏算的是一部分计算，不是搬数据**：注意力里 Q·Kᵀ 和 注意力权重·V 这两次矩阵乘法没有参数，不在 6N 里。每个 token 大约还要 12 × 层数 × T × d = 12 × 8 × 340 × 768 ≈ 2500 万次浮点运算，6N ≈ 3.8 亿，所以 MFU 被低估了约 6.5%。FLOPs 公式本来就只数计算，搬数据体现在「花了多少时间」上，而不是「做了多少计算」。
   - **pad 也算进去了**：`tokens_per_step = 32 × 340` 包括了 42% 的 pad。只算有效 token 的话，有效 MFU 约 18.8% × 58.2% ≈ **11%**。
   - **怎么提高**：packing（少算 42% 的 pad）、`torch.compile`（把逐元素运算融合成少数几个 kernel，减少反复读写 HBM）、用更大的 batch。现成的 `--use_compile 1` 参数可以试一试。
   - 面试时可以这样说：「小模型的 MFU 天然低，因为矩阵乘法太小、逐元素运算和框架开销占比高；大模型训练的 MFU 一般在 40%–60%。」

## 今天卡住的地方

- **pad 和 eos 用同一个 token 的坑**：以为问题是「eos 填得太多，模型对 eos 有偏差」。其实 pad 位置不算 loss，真正的问题是按 token 的值去 mask，会把句末真正的 eos 也 mask 掉，模型就学不会停。mask 要按位置做。
- **梯度累积和 -100**：以为 `ignore_index` 以后还是对所有 token 求平均，要加 `size_average` 才能只算有效 token。其实默认的 `reduction='mean'` 已经只对有效 token 平均；问题出在多个 micro-batch 之间是「平均数的平均」，有效 token 少的 micro-batch 每个 token 的权重被放大了。
- **GradScaler 解决的是下溢，不是上溢**：fp16 的最小正数约 6e-8，小梯度会变成 0。先把 loss 乘大再 backward，step 前再除回来；遇到 inf 就跳过这一步，并把缩放倍数减半。bf16 的指数位和 fp32 一样多，不需要它。
- **梯度裁剪是全局范数**：所有参数的梯度拼起来算一个 L2 范数，超过阈值就整体等比例缩小，方向不变。
- **AdamW 的状态是参数的 2 倍**（m、v 都是 fp32）；混合精度全量训练每个参数约 16 字节。
- **6ND 只数权重矩阵乘法的计算量**：注意力的两次矩阵乘法没算进去；搬数据不体现在 FLOPs 里，体现在耗时上。小模型的 MFU 低，主要是矩阵太小、逐元素运算和框架开销占比高。

## 明天要补的

- Day 11：读 SFT 脚本（chat template、只对 assistant 部分算 loss），从今天的 `pretrain_768.pth` 出发跑 SFT，并和预训练模型对比生成效果。
