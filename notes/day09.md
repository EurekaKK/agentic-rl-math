# Day 9：精读 MiniMind 模型代码

## 已经准备好的（不用你做）

- 本地 `.venv` 装了 `transformers==4.57.6`（和服务器 `llm` 环境同版本），现在可以在 Mac 上直接 `import` MiniMind 的模型，今天全程在本地 CPU 上做，不用连服务器。
- 练习骨架：`learn/day09_minimind/probe.py`，5 个函数待写。

## 今天你要做的

### 第一步：读代码（约 1 小时）

只读一个文件：`third_party/minimind/model/model_minimind.py`，共 292 行。按下面的顺序读，**MoE（第 148–181 行）今天跳过**，config 里 MoE 相关的字段也跳过。

| 顺序 | 行号 | 内容 | 对照 |
|---|---|---|---|
| 1 | 10–45 | `MiniMindConfig`：各个超参数的默认值 | Day 8 第 3 题 |
| 2 | 50–60 | `RMSNorm` | Day 5 `components.py` 的 RMSNorm |
| 3 | 62–84 | `precompute_freqs_cis`、`apply_rotary_pos_emb`。YaRN 那个 `if` 分支（第 64–73 行）先跳过 | Day 5 `precompute_rope`、`apply_rope`；Day 7 `rope_long.py` |
| 4 | 136–146 | `FeedForward`：SwiGLU | Day 5 SwiGLU |
| 5 | 86–134 | `repeat_kv`、`Attention`：GQA、QK-Norm、KV Cache、两条注意力计算路径 | Day 6 手写的 MHA |
| 6 | 183–199 | `MiniMindBlock`：Pre-Norm 和残差 | Day 6 Block |
| 7 | 201–258 | `MiniMindModel`、`MiniMindForCausalLM`：embedding、RoPE 缓存、`start_pos`、权重共享、loss | Day 4 GPT |
| 8 | 260–292 | `generate`：采样循环、KV Cache 怎么一步步传下去 | Day 4 的 generate |

读的时候，**每个张量都在旁边标上形状**（用 B、T、H、H_kv、D 这些符号）。读到 `Attention.forward` 时尤其要标，它是今天的重点。

### 第二步：写练习（约 40 分钟）

完成 `learn/day09_minimind/probe.py` 里的 5 个函数，然后运行：

```bash
.venv/bin/python learn/day09_minimind/probe.py
```

1. RoPE：和 Day 5 的实现对上（注意两边张量形状的约定不同）
2. `repeat_kv`：用 `repeat_interleave` 重写一遍
3. KV Cache 的显存：写出公式，算 MiniMind 和 Qwen2.5-1.5B 的数
4. KV Cache 的正确性：逐个 token 前向的 logits 要和整段前向一致
5. KV Cache 的速度：有缓存和没缓存各生成一次，比较用时

### 第三步：回答问题（约 20 分钟）

写在下面「我的回答」里。

1. **RMSNorm**：MiniMind 的 RMSNorm 在 `forward` 里先 `x.float()`，算完再 `.type_as(x)` 转回去。为什么要这样？如果训练用 bf16，直接在 bf16 下算 `x.pow(2).mean()` 会有什么问题？你 Day 5 写的版本有这一步吗？

   主要就是防止量化版本(比如用bf16量化)的精度丢失问题，都转成float64算完再转回去

2. **RoPE**：
   - 第 63 行的 `freqs` 和 Day 5 你写的 `theta` 是不是同一个东西？
   - MiniMind 把第 j 维和第 j + D/2 维配成一对旋转，而 RoPE 论文里是第 2j 维和第 2j+1 维配对。两种配对方式都对吗？为什么？（提示：配对方式只要 q 和 k 一致就行，想想对 q·k 的结果有没有影响。）
   - RoPE 的 cos、sin 是在哪里算的、算了多长？每次前向时怎么取出当前这段 token 需要的部分？

   一个东西，就是channel维不同位置对应的频率，数学上等价；都对，本质一样，因为qk向量点积就是对应位置相乘，具体哪个位置承接什么频率没有本质区别；cos\sin应该作为模型的初始化参数，长度直接算到max_token，每次按照位置下标取就行了

3. **QK-Norm**（Day 8 留的问题）：第 117 行在 RoPE 之前对 q、k 每个头分别做 RMSNorm。它想解决什么问题？（提示：想想 q·k 的值如果越来越大，softmax 会变成什么样，梯度会怎样。）它的 weight 形状是多少，是按 hidden_size 还是按 head_dim？

   归一化一下，防止qk的方差太差导致概率分布太尖锐？可能是分成多头，头内部归一化一下吧；weight的形状就是(head_dim, )一维的，广播到xq\xk的维度；按head_dim，分头之后再归一化

4. **GQA**：

   - 默认配置下，`xq`、`xk`、`xv` 在 `view` 之后的形状分别是什么？经过 `repeat_kv` 和 `transpose` 之后呢？
   - 第 0 个 kv 头被哪几个 q 头共用？
   - KV Cache 里存的是 `repeat_kv` **之前**还是**之后**的 k、v？为什么这一点很重要？（结合练习 3 的数字回答。）

   B,T,HQ,head_dim 和B,T,HKV,head_dim repeat之后k和v的形状跟q一样了，转置之后就是B,HQ,T,head_dim；repeat是interleave形式，所以是被0，1q头共用；存之前的，存之后的话显存占用高了，明明需要用到的时候再repeat就可以了

5. **KV Cache**：
   - 为什么只缓存 k 和 v，不缓存 q？
   - 缓存的 k 是 RoPE **之前**还是**之后**的？如果缓存的是 RoPE 之前的，会有什么问题？
   - `generate` 第 270 行 `input_ids[:, past_len:]`：有缓存时每一步实际喂给模型几个 token？没缓存时呢？用这个解释练习 5 的速度差，并说说生成第 n 个 token 时，两种方式的计算量各和 n 是什么关系。

   因为预测next token需要用到最新的一个q和之前整个上下文的kv，所以q缓存没意义；之后的，因为一定要加上位置信息，缓存rope之前的还得再计算一遍；有缓存实际上只传最新的一个token，没有就是从0开始的全部token，所以速度差在于token到qkv的token长度？但是这个不是并行的矩阵运算吗，计算量差距是n^2倍

6. **两条注意力路径**：第 125 行在什么条件下走 `F.scaled_dot_product_attention`（Flash Attention），什么条件下走手写的那条？为什么有 `past_key_value` 时不能直接用 `is_causal=True`？（提示：有缓存时 q 的长度是 `seq_len`，k 的长度是 `past_len + seq_len`，对照第 129 行手写的 mask 是加在哪几列上的。）

   flash attention不是还没有学过吗，不是很懂

7. **Block 和输出**：
   - MiniMind 是 Pre-Norm 还是 Post-Norm？和 Day 6 你写的一致吗？最后的 `self.norm` 是做什么的？
   - 第 247 行权重共享是怎么实现的？这一行之后 `embed_tokens.weight` 和 `lm_head.weight` 是两个张量还是同一个？
   - 第 256 行算 loss 时 logits 和 labels 各错开了一位，为什么？`ignore_index=-100` 是给什么用的？（Day 11 的 SFT 会用到。）

   pre，一致的，最后的norm是进lm_head分类头之前的归一化，常规操作；embedding的weights就是一个vocab_size*hidden_size的矩阵，根据token号索引然后应用对应的参数，那lm的参数是反过来的hidden_size乘vocab_size，我理解共享参数之后，如果预测的下一个token的hidden_state接近某个token的hidden_state，那乘weights的转置对应这一行的值就很高；是同一个吧，不然共享的意义是什么，转置一下就能用；做的是预测下一个token啊，所以就错开一位，ignore_index主要是给一些位置加掩码，不计算对应位置的loss吧，比如sft只计算assistant回答部分的loss

8. **面试题**：用 2–3 分钟口述「一个 token 从输入到输出，在 MiniMind 里经过了哪些计算」，从 embedding 讲到 lm_head，说出每一步张量的形状。写成提纲就行。

   我自己在纸上写了一下，你把面试的好答案直接画个图放在下面吧

## 练习结果

`learn/day09_minimind/probe.py` 全部通过（本地 CPU，随机初始化的模型）：

| 练习 | 结果 |
|---|---|
| 1. RoPE 和 Day 5 对拍 | cos 误差 9.5e-7，旋转后 q 误差 2.9e-6，只是浮点误差 |
| 2. `repeat_interleave(x, n_rep, dim=2)` | 和 `repeat_kv` 完全相等；用 `repeat` 会得到 `kv0 kv1 kv2 kv3 kv0 …`，q 头配错，但形状一样、不报错 |
| 3. KV Cache 显存 | 2 × 层数 × H_kv × B × T × D × 字节数。MiniMind 2K 上下文 24 MiB；Qwen2.5-1.5B 32K 上下文 GQA 0.88 GiB，MHA 5.25 GiB |
| 4. KV Cache 正确性 | prefill 16 个 token，再逐个喂 8 个，最大误差 4.7e-6 |
| 5. KV Cache 速度 | 生成 64 个 token 快 2.7 倍，生成 256 个 token 快 4.5 倍 |

## 读代码时讨论的问题

- **`intermediate_size` 为什么乘 π**：没有理论依据，是作者选的经验倍数（768π → 向上取整到 64 的倍数 → 2432，约 3.17 倍）。SwiGLU 和 4 倍 FFN 参数量对齐的倍数是 8/3，实际模型按参数预算调整（LLaMA 约 2.69，Qwen2.5-1.5B 约 5.83）。取整到 64 或 256 的倍数，是为了让 GPU 矩阵乘法的分块对齐。
- **dropout 用得多不多**：MiniMind 留了 dropout（embedding 后、注意力权重、注意力输出），但默认是 0。现代 LLM 预训练基本不用：数据量远大于模型容量、通常只训一个 epoch，不会过拟合，加了只会拖慢收敛。小数据微调时才用，比如 LoRA dropout 0.05–0.1。RL 训练要关掉，否则同一个输入两次前向的概率不同，新旧策略的概率比有噪声。
- **`repeat_kv` 的三步**：`None` 插入副本维 → `expand` 扩成 n_rep 份（stride 为 0，不复制数据）→ `reshape` 合并成 H_kv × n_rep 个头（这一步才真正复制）。结果是相邻的 q 头共用一个 kv 头。
- **因果 mask 的写法**：`triu(1)` 加 `-inf` 和 `masked_fill(tril == 0, -inf)` 数学上等价。真正的区别是 `[..., -seq_len:]`：mask 只加在最后 seq_len 列上，即**右下角对齐**，有 KV Cache 时 q 比 k 短也能用；Day 4 的 `tril[:T, :T]` 是左上角对齐，只能用于 q、k 一样长的情况。`+=` 是原地操作，比 `masked_fill` 少申请一块 B·H·T·T 的显存，但这都是小优化，大头是 scores 矩阵本身 O(T²) 的显存。padding mask 用 `-1e9` 而不用 `-inf`，是为了防止整行被遮掉时 softmax 算出 NaN。
- **整数下标和切片**：`ids[:, t]` 去掉这一维，`ids[:, t:t+1]` 保留。形状不一致时，`(B, 1, V) - (B, V)` 会广播成 `(B, B, V)`，不报错，但算的是错的。比较两个张量前先打印 shape。

## 回答批注

- **第 1 题**：方向对（防止精度损失），但有两个说法要纠正：
  - **bf16 在这里不是「量化」，是混合精度训练用的数据格式。** 量化一般指推理时把权重压到 int8、int4 这类格式。Day 10 会讲 bf16 混合精度。
  - **`x.float()` 转的是 float32，不是 float64。**
  - **为什么要转**：bf16 的尾数只有 7 位，大约只有 2–3 位有效数字，相对误差约 0.4%。`x.pow(2).mean()` 要把 768 个平方加起来，每加一次都舍入一次，误差会累积。实测：768 个随机数在 bf16 下算均方，相对误差约 0.3%。归一化的分母不准，每个 token 向量的缩放就会有偏差，而且每层都要做两次。所以惯例是：**归一化、softmax、loss 这类涉及求和、指数的运算，都转成 float32 算**。矩阵乘法可以用 bf16，GPU 内部会用 float32 累加。第 128 行注意力的 scores 也先 `.float()` 再 softmax，是同一个道理。
  - 如果用 fp16（不是 bf16），还有溢出问题：fp16 最大只能表示 65504，元素绝对值超过 256，平方就溢出了。bf16 的表示范围和 float32 一样，没有这个问题，只有精度问题。
  - 你 Day 5 写的版本没有这一步，在 float32 下训练没问题，用 bf16 训练时就要加上。
- **第 2 题**：三问都对。补充：
  - 第二问的严格说法：两种配对方式只差一个**固定的维度置换**。q 和 k 用同一个置换，点积不变（点积就是对应维度相乘再求和，求和与顺序无关）。但是**用一种约定训练出的权重，不能直接拿到另一种实现里用**，要先对 q_proj、k_proj 的输出维度做同样的置换。HuggingFace 把 Meta 原版 LLaMA 权重（相邻两维配对）转成自己的格式（前后两半配对）时，转换脚本里就有一个 `permute` 函数专门干这件事。
  - 第三问的位置：在 `MiniMindModel.__init__` 里调用 `precompute_freqs_cis`，长度算到 `max_position_embeddings = 32768`；前向时第 224 行用 `[start_pos : start_pos + seq_length]` 切出需要的那一段，有 KV Cache 时 start_pos 就是缓存的长度。
  - 「作为模型的初始化参数」要改一个词：它是 **buffer，不是参数**。`register_buffer` 注册的张量会跟着 `.to(device)` 移动，但不参与训练、没有梯度。`persistent=False` 表示不存进 state_dict，因为随时可以重新算出来，没必要占 checkpoint 的空间。第 221 行的检查就是为了应对「加载模型时 buffer 没被初始化」的情况。
- **第 3 题**：方向对，把逻辑说完整：
  - 注意力分数是 q·k / √D = |q|·|k|·cosθ / √D。√D 只能抵消维度带来的放大，**管不了 q、k 本身的模长**。训练中权重会变大，q、k 的模长跟着变大，分数可能变成几十甚至上百。
  - 分数太大时，softmax 接近 one-hot，几乎所有注意力都集中在一个 token 上。这时 softmax 处于饱和区，梯度接近 0，这个头基本学不动了。这种现象叫**注意力熵坍缩**，在大模型、大学习率的训练里，往往表现为 loss 突然飙升（loss spike）。
  - QK-Norm 把每个头的 q、k 都归一化到固定的尺度，模长不再随训练变大，分数的大小就被限制住了，训练更稳定。Qwen3、OLMo 2、Gemma 3 都用了。
  - **为什么按 head_dim 归一化**：注意力是每个头单独算的，要控制的是每个头内部 q·k 的大小，所以对每个头的 D 维向量单独归一化。如果对整个 hidden_size 归一化，一个头的模长很大时会挤压其他头，控制不住每个头自己的分数。weight 的形状是 `(96,)`，8 个头共用。
- **第 4 题**：全对。具体的数：`xq` 是 `(B, T, 8, 96)`，`xk`、`xv` 是 `(B, T, 4, 96)`；repeat 后都是 `(B, T, 8, 96)`，transpose 后是 `(B, 8, T, 96)`。缓存存的是 repeat 之前的，MiniMind 省 2 倍，Qwen2.5-1.5B 省 6 倍（练习 3 的 5.25 → 0.88 GiB）。补一句：MiniMind 每一步都会用 `repeat_kv` 临时复制一份；vLLM、FlashAttention 这类推理框架连这一步都省了，计算时直接用「第 i 个 q 头读第 i // n_rep 个 kv 头」的下标方式。
- **第 5 题**：前两问对，第三问的结论要改：**差距不是 n² 倍，大致是 n 倍**。生成第 n 个 token 时（上下文长度为 n，P 为参数量）：

  | | 喂进去的 token | 线性层（QKV、O、FFN、lm_head） | 注意力 | 合计 |
  |---|---|---|---|---|
  | 有缓存 | 1 个 | 约 2P | 1 个 q 对 n 个 k，O(n·D) | O(P + n·D) |
  | 没缓存 | n 个 | 约 2P × n | n 个 q 对 n 个 k，O(n²·D) | O(n·P + n²·D) |

  对小模型来说，线性层的计算是大头，所以每一步差 n 倍左右。生成 N 个 token 总共差 N 倍左右：有缓存是 O(N·P)，没缓存是 O(N²·P)。
  - 你问「这不是并行的矩阵运算吗」，**这个问题问得非常好，正好解释了为什么实测只快 2.7–4.5 倍，而不是几十倍。** 我测了单次前向的用时：1 个 token 8 ms，32 个 token 10 ms，128 个 token 22 ms，512 个 token 61 ms。**喂 1 个和喂 32 个 token 几乎一样快。** 原因是：
    - 每次前向，不管处理几个 token，都要把全部权重从内存读一遍（6400 万参数，float32 约 256 MB），再加上 Python 和逐个启动算子的固定开销。token 少的时候，时间主要花在这些上面，多出来的计算靠并行几乎是免费的。
    - token 多到一定程度，计算量本身成为瓶颈，时间才开始跟着 token 数线性增长。所以生成越长，加速比越大：64 个 token 快 2.7 倍，256 个快 4.5 倍。
  - 这就是推理优化里最重要的一个概念：**prefill（一次处理整段 prompt）是计算密集的（compute-bound），decode（每次生成 1 个 token）是访存密集的（memory-bound）。** decode 时 GPU 的算力大部分是闲着的。所以 vLLM 会把很多条序列拼成一个 batch 一起 decode：读一遍权重，同时给几百条序列各算一个 token，吞吐量成倍提高。阶段 2 用 vLLM 做 GRPO 的 rollout，快就快在这里。
- **第 6 题**（没答，补全）：Flash Attention 确实还没学，这题本来也是在提前铺垫。先说结论，原理留到 Day 27 复习八股时再展开。
  - **Flash Attention 是什么**：一种更快、更省显存的注意力实现，**计算结果和手写的完全一样**。它把 q、k、v 分成小块，放到 GPU 片上很小但很快的缓存（SRAM）里算，用「在线 softmax」的技巧边算边合并，**从头到尾不把 T × T 的 scores 矩阵完整写进显存**。显存从 O(T²) 降到 O(T)，速度也更快，因为瓶颈在读写显存，不在计算。因果 mask 下，整块都在上三角里的块直接跳过不算。PyTorch 的 `F.scaled_dot_product_attention` 会根据条件自动选用 Flash Attention 这类高效实现。
  - **第 125 行走 Flash 路径的条件**，要同时满足：PyTorch 有这个函数且配置打开了 `flash_attn`；`seq_len > 1`；没有 KV Cache（`past_key_value is None`）；没有 padding（`attention_mask` 是 None 或全 1）。其他情况都走手写路径：逐个 token 生成（有缓存、seq_len = 1），或者 batch 里有 padding。
  - **为什么有缓存时不能用 `is_causal=True`**：PyTorch 文档写明，`is_causal=True` 的 mask 是 `torch.ones(L, S).tril()`，也就是**左上角对齐**。q 长 3、k 长 8 时，第 0 个 q 只能看第 0 个 k，但它实际在第 5 个位置，应该能看前 6 个。我实测了一下：q 长 3、k 长 8 时，`is_causal=True` 的结果和左上角对齐的手写结果一致（误差 2e-8），和正确的右下角对齐结果差 1.2，完全不对。手写路径第 129 行用 `[..., -seq_len:]` 做的是右下角对齐，所以有缓存时只能走手写路径。（新版 PyTorch 提供了右下角对齐的 `causal_lower_right`，MiniMind 没用。）
  - 逐个 token 生成时，scores 只有 1 × (past_len + 1)，本来就很小，用不用 Flash Attention 差别不大。
- **第 7 题**：
  - **Pre-Norm**：对。但「最后的 norm 是常规操作」要说出原因：Pre-Norm 结构里，每个子层的输出直接加回残差流，**残差流本身从来没有被归一化过**，越往后层数越多，数值越大。所以送进 lm_head 之前，必须再做一次归一化。原始 Transformer 的 Post-Norm 每层结尾都已经归一化过，就不需要最后这一层。
  - **权重共享**：结论对，是同一个张量。第 247 行 `self.model.embed_tokens.weight = self.lm_head.weight` 是把**同一个 Parameter 对象**赋给两个模块，不是复制。训练时两处的梯度会累加到这一个张量上。
    - 纠正一个形状：`nn.Linear(768, 6400)` 的 weight 存的是 `(out, in) = (6400, 768)`，前向时计算 `x @ W.T`。所以它和 `nn.Embedding(6400, 768)` 的 weight **形状完全一样，不用手动转置**。
    - 你的直觉对：lm_head 输出的第 i 个 logit = 最后的 hidden state 和第 i 个 token 的 embedding 的点积。hidden state 和哪个 token 的 embedding 方向最接近，哪个 token 的分数就最高。
  - **loss 错一位**：对，就是因为在预测下一个 token。说得更具体一点：第 t 个位置的 logits 是在「看了第 0 到 t 个 token」之后，预测**第 t+1 个** token。所以 `logits[:, :-1]` 和 `labels[:, 1:]` 对齐：最后一个位置没有下一个 token 可以预测，去掉；第一个 token 没有任何东西预测它，也去掉。
    - 和 Day 4 对比：Day 4 是在**取数据时**错位的（`y = data[i + 1 : i + 1 + block_size]`），模型拿到的 x、y 已经对齐。MiniMind 是在**模型里**错位的：`dataset/lm_dataset.py` 第 56 行直接 `labels = input_ids.clone()`，传进模型的 labels 和输入一模一样，由第 256 行负责错开。HuggingFace 的模型都是后一种约定，所以用 HF 模型训练时，labels 不要自己再错一位，否则就错了两位。
  - **`ignore_index=-100`**：对。labels 里值为 -100 的位置不算 loss，也不贡献梯度。MiniMind 里有两个用途：
    - **padding**：预训练数据集第 57 行，把 pad token 的位置设成 -100。
    - **SFT 只学 assistant 的回答**：SFT 数据集的 `generate_labels`（第 91–107 行）先把整条 labels 填成 -100，只在 assistant 回答的范围内填回真实的 token。这样模型只学习怎么回答，不学习复述问题。Day 11 会细读这段。
    - 阶段 3 的「工具返回的 token 不参与 loss」也是同一个机制：工具输出是环境给的，不是模型生成的，不应该让模型去学着「预测」它们。
- **第 8 题**：见下面的图和口述提纲。

### 第 8 题：一个 token 在 MiniMind 里的完整路径

符号：B = batch，T = 序列长度，C = 768（hidden_size），H = 8（q 头数），H_kv = 4，D = 96（head_dim），F = 2432（intermediate_size），V = 6400（vocab_size），8 层。

```mermaid
flowchart TB
    IN["input_ids<br/>(B, T)"] --> EMB["embed_tokens 查表<br/>(B, T, C)"]
    EMB --> BLOCK

    subgraph BLOCK["MiniMindBlock × 8"]
        direction TB
        N1["input_layernorm（RMSNorm）<br/>(B, T, C)"] --> QKV["q_proj / k_proj / v_proj<br/>q: (B, T, H, D)<br/>k, v: (B, T, H_kv, D)"]
        QKV --> QKN["q_norm / k_norm<br/>每个头单独 RMSNorm"]
        QKN --> ROPE["RoPE：旋转 q、k<br/>cos/sin 从 start_pos 开始取"]
        ROPE --> CACHE["拼接 KV Cache（存 repeat 之前的 k、v）<br/>k, v: (B, past+T, H_kv, D)"]
        CACHE --> REP["repeat_kv + transpose<br/>q: (B, H, T, D)<br/>k, v: (B, H, past+T, D)"]
        REP --> ATT["softmax(q·kᵀ / √D + 因果 mask) · v<br/>(B, H, T, D)"]
        ATT --> O["合并头 + o_proj<br/>(B, T, C)"]
        O --> R1(("+ 残差"))
        R1 --> N2["post_attention_layernorm（RMSNorm）"]
        N2 --> FFN["SwiGLU：down( silu(gate(x)) ⊙ up(x) )<br/>(B, T, C) → (B, T, F) → (B, T, C)"]
        FFN --> R2(("+ 残差"))
    end

    BLOCK --> FN["最后的 norm（RMSNorm）<br/>(B, T, C)"]
    FN --> HEAD["lm_head（和 embedding 共享权重）<br/>logits: (B, T, V)"]
    HEAD --> OUT["训练：logits[:, :-1] 和 labels[:, 1:] 算交叉熵<br/>推理：取最后一个位置，温度 / top-k / top-p 采样出下一个 token"]
```

**口述提纲（2–3 分钟）**：

1. **输入**：token 编号 `(B, T)`，查 embedding 表，得到 `(B, T, 768)`。
2. **8 个相同的 Block**，每个都是 Pre-Norm 结构，两个子层，各带一条残差：
   - **注意力子层**：RMSNorm → 投影出 q（8 个头）、k 和 v（各 4 个头，GQA），每头 96 维 → 对 q、k 做 QK-Norm → RoPE 注入位置 → 推理时拼接 KV Cache → 把 kv 头复制成 8 个 → 带因果 mask 的缩放点积注意力 → 合并头，经过 o_proj 回到 768 维 → 加回残差。
   - **FFN 子层**：RMSNorm → SwiGLU，768 升到 2432 再降回 768 → 加回残差。
3. **输出**：最后一个 RMSNorm → lm_head（和 embedding 共享权重）投影到 6400 维的 logits。
4. **训练**时错开一位算交叉熵，`-100` 的位置不算；**推理**时只取最后一个位置的 logits 采样，新 token 拼回输入，靠 KV Cache 每步只计算 1 个 token。
5. **能加分的点**（被追问时说）：GQA 让 KV Cache 省一半；QK-Norm 防止注意力分数过大；RMSNorm、softmax 在 float32 下算；`tie_word_embeddings` 省了 490 万参数，占模型的 8%。

## 今天卡住的地方

- RMSNorm 为什么转 float32：bf16 只有 2–3 位有效数字，求和时误差累积。归一化、softmax、loss 都要用 float32 算。
- KV Cache 的加速比：以为「矩阵运算是并行的，所以差 n² 倍」，实际上每步差约 n 倍；而且 token 少时两者差不多快，因为时间主要花在读权重和固定开销上。由此引出 prefill 是 compute-bound、decode 是 memory-bound。
- 「权重已经在显存里，为什么每步还要读一遍」：计算只能在片上的寄存器、SRAM 里做，A800 片上合计只有几十 MB（SRAM 约 20 MB，L2 40 MB），放不下几 GB 的权重，所以每一步、每一层都要从 HBM（80 GB，约 2 TB/s）重新搬进来。Qwen2.5-1.5B 每 decode 一步，搬权重约 1.5 ms，计算只要约 0.01 ms，GPU 大部分时间在等数据。解决办法是一次搬运多算几份：prefill 一次处理整段 prompt，vLLM 把很多条序列拼成 batch 一起 decode。Flash Attention 也是同一个思路：让中间结果留在 SRAM，不写回 HBM。
- Flash Attention 没学过，第 6 题没答出来。先记住：结果和手写的一样，靠分块和在线 softmax 省掉 T × T 的显存；`is_causal=True` 是左上角对齐，有 KV Cache 时不能用。

## 明天要补的

- Day 10：读预训练脚本 `trainer/train_pretrain.py`：数据打包、next-token loss（今天第 7 题的错位）、学习率调度、梯度累积、bf16 混合精度（今天第 1 题的延伸）。然后在服务器的 tmux 里启动预训练。
- Flash Attention 的原理（分块、在线 softmax）留到 Day 27 复习八股时补。
