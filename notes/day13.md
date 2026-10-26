# Day 13：读 DPO 实现，跑 DPO，观察 chosen 和 rejected 的 reward

## 已经准备好的（不用你做）

- **数据**：`dpo.jsonl` 在服务器 `datasets/external/minimind_dataset/`，17,166 对偏好数据，格式是 `{"chosen": [user, assistant], "rejected": [user, assistant]}`，同一个问题配一好一坏两个回答。中文大约一半，其余是英文。本地放了随机抽的 2000 对：`data/dpo_sample2k.jsonl`。
- **为什么 `max_seq_len` 用 1024**：统计了这 2000 对的 chat template 长度，中位数 549、95% 分位 973、最大 1234。1024 只截断约 2.9%，就用脚本默认值。顺便看了一眼长度偏差：chosen 和 rejected 的回答平均都是约 427 个 token，chosen 更长的只占 47.5%，所以这份数据**没有明显的「越长越好」偏差**。
- **加了 reward 日志**：原版 `train_dpo.py` 只打印 loss。我在 `dpo_loss` 里加了几行，额外打印 `chosen_reward`、`rejected_reward`、`margin`、`reward_acc`，不改变训练本身。改动可以这样看：

  ```bash
  git -C third_party/minimind diff
  ```

- **启动脚本** `scripts/dpo_minimind.sh`：从 Day 11 的 `full_sft_768.pth` 出发，policy 和 reference 都从它初始化；1 个 epoch、batch 4、β=0.15、每 20 步打一次日志。
- **跑了两组，只改学习率**（Claude 代跑，两组同时在 GPU 上跑）：
  - `day13-dpo-lr4e-8`：MiniMind 的默认学习率 4e-8，输出 `dpo_768.pth`
  - `day13-dpo-lr1e-6`：学习率放大 25 倍到 1e-6，输出 `dpo_lr1e-6_768.pth`
  - 两组都已跑完（各 4292 步，约 25 分钟），日志和权重已拉回本地 `data/day13-dpo-*.log`、`checkpoints/minimind/dpo*_768.pth`。
- **练习骨架**：`learn/day13_dpo/lab.py`，5 组函数待写。练习 1、2 不需要权重，现在就能做。

## 今天你要做的

### 第一步：读代码（约 40 分钟）

| 顺序 | 文件和行号 | 内容 | 对照 |
|---|---|---|---|
| 1 | `dataset/lm_dataset.py` 125–178 | `DPODataset`：一条样本产出哪 6 个张量；chosen 和 rejected 是不是同一个 prompt | Day 11 的 `SFTDataset` |
| 2 | `dataset/lm_dataset.py` 180 起 | `generate_loss_mask`：mask 只盖住哪一段 | Day 11 的 loss mask |
| 3 | `trainer/train_dpo.py` 25–31 | `logits_to_log_probs`：`gather` 在取什么 | |
| 4 | `trainer/train_dpo.py` 34–54 | `dpo_loss`：**先自己写出公式，再对着代码逐行认** | 论文公式 (7) |
| 5 | `trainer/train_dpo.py` 57–97 | 训练循环：为什么把 chosen 和 rejected `cat` 成一个 batch；ref 前向为什么放在 `no_grad` 里 | |
| 6 | `trainer/train_dpo.py` 178–190 | 怎么建 reference model：从哪个权重加载、怎么冻结；优化器里只有谁 | Day 12 的冻结 |
| 7 | `trainer/train_dpo.py` 128–152 | 默认超参：lr 4e-8 和 SFT 的 1e-5 差多少倍；β 是多少 | Day 11 |

可以先 diff 一下 SFT 脚本，只看不同的地方：

```bash
diff third_party/minimind/trainer/train_full_sft.py third_party/minimind/trainer/train_dpo.py
```

**DPO 公式推导的思路**（读第 4 步之前先看懂这一段，细节在第三步的题里自己补）：

1. RLHF 的目标：最大化 reward，同时用 KL 惩罚别离 reference 太远：`max_π E[r(x,y)] − β·KL(π || π_ref)`。
2. 这个优化问题有**闭式最优解**：`π*(y|x) = π_ref(y|x) · exp(r(x,y)/β) / Z(x)`。
3. 把它反过来写，reward 就能用 policy 表示：`r(x,y) = β·log(π*(y|x)/π_ref(y|x)) + β·log Z(x)`。
4. 人类偏好用 Bradley-Terry 模型建模：`P(y_w ≻ y_l) = σ(r(x,y_w) − r(x,y_l))`。两个 reward 相减，**同一个 x 的 `β·log Z(x)` 正好抵消**。
5. 代入后对偏好数据做最大似然，就是 DPO loss：`−log σ(β·[log π(y_w)/π_ref(y_w) − log π(y_l)/π_ref(y_l)])`。不需要单独训练 reward model，也不需要采样。

如果想看原文：DPO 论文是 *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*（Rafailov et al., 2023），推导在第 4 节和附录 A.1。

### 第二步：写练习（约 50 分钟）

完成 `learn/day13_dpo/lab.py` 里的 5 组函数，然后运行：

```bash
.venv/bin/python learn/day13_dpo/lab.py
```

1. **DPO loss**：实现 `sequence_logps` 和 `dpo_loss`，和 MiniMind 的实现对上数，并验证 policy == ref 时 loss 等于 ln2
2. **梯度系数**：手推 `∂loss/∂margin`，和 autograd 对比，看 β 怎么影响「已经学会的样本」
3. **真实模型**：用 `full_sft` 当 ref，两个 DPO 权重当 policy，算 32 对数据上的 reward、margin、准确率，以及 chosen 本身的概率变化
4. **训练曲线**：解析两份训练日志，画 reward、margin、loss 曲线，存到 `notes/figures/day13_dpo_rewards.png`
5. **生成对比**：SFT 和两个 DPO 模型在同样的问题上各怎么回答

练习 1、2 现在就能跑；3–5 等权重和日志拉回来。

### 第三步：回答问题（约 30 分钟）

回答直接写在每道题下面。

1. **数学**：
   - 用自己的话把上面 5 步推导串起来。哪一步让 DPO 不需要显式的 reward model？`Z(x)` 为什么会消掉？如果 chosen 和 rejected 对应的 prompt 不一样，还能消掉吗？
   
     第一步，RLHF希望做的事情就是最大化模型输出的reward$r(y,x)$，然后通过kl散度让policy更新别离ref太远；第二步这个最优化问题是有解的；通过解反过来用policy表示reward；然后用w、l的reward相减就能去掉$\beta \log Z(x)$；代入之后做最大似然就得到了dpo loss

     因为W、L的reward相减，他们输入的x是一样的，所以Z(x)能去掉，不一样就消不掉了

     **补充**：主线对。补两点：
     - 让 DPO「不需要 reward model」的是**第 3 步**：把 reward 写成 `β·log(π/π_ref) + β·log Z(x)`，reward 不再是一个单独的网络，而是 policy 本身的函数。第 4 步消掉 `Z(x)` 只是让这个式子变得能算。
     - 第 2 步的「有解」要说清楚：是**闭式解** `π* ∝ π_ref · exp(r/β)`，即在 ref 的基础上按 reward 指数加权。`Z(x)` 要对所有可能的回答求和，算不出来，所以必须靠第 4 步抵消。
     - `Z(x)` 只依赖 prompt，所以偏好对**必须是同一个 prompt** 下的两个回答。这也是 DPODataset 里 chosen 和 rejected 共享 user 部分的原因。
   
   - 隐式 reward `β·log(π/π_ref)` 是什么意思？训练开始时 chosen 和 rejected 的 reward 各是多少？初始 loss 是多少？
   
     这个reward的核心就是衡量policy模型输出某个label（chosen或rejected）比ref的概率差；训练开始时chosen和rejected的reward大概是-0.029和-0.216（lr=1e-6）；初始loss是0.6左右

     **补充**：含义基本对，但后两问错了：
     - **含义**：准确地说是「policy 相对 ref，把这条回答的 log 概率提高了多少，再乘 β」，是 log 概率之差，不是概率之差。它是一个**相对量**：reward 为正，只说明 policy 比 ref 更偏向这条回答，不说明这条回答本身好。
     - **训练开始时两个 reward 都严格等于 0**：policy 和 ref 从同一份 `full_sft` 加载，`log π = log π_ref`。-0.029 和 -0.216 是「前 10% 记录点的平均值」，那时已经训练了几百步。
     - **初始 loss 严格等于 `−log σ(0) = ln2 ≈ 0.693`**，练习 1 里验证过。日志第一条（第 20 步）是 0.66 左右，是因为已经更新了 20 步，而且每个 batch 只有 4 对，噪声很大。
   
   - 练习 2 推出的梯度系数说明了什么？DPO 对「已经分对的样本」和「分错的样本」用力是否一样？β 变大、变小分别会怎样？
   
     说明优化只优化margin，而不是单独提高chosen的概率或降低rejected的概率；dpo对已经分对的样本，因为margin比较大，算出来的梯度绝对值比较小，所以用力小，而分错的样本margin是负的，梯度的绝对值比较大，用力大；beta越大已经分开的样本越快被“放过”、越小衰减得越慢，模型能一直推进

     **补充**：后两点对。第一句要改：梯度系数 `−β·σ(−β·margin)` 说明的不是「只优化 margin」（这一点从 loss 本身就能看出来），而是 **DPO 自带难样本加权**：每一对的权重是 `σ(−β·margin)`，也就是「模型当前判断这一对的错误程度」。分错的样本权重接近 1，已经分开的接近 0。这和 logistic 回归一样，也是 DPO 比「直接最大化 margin」更稳的原因：margin 不会被无限推大。
     β 再补一层：β 越大，同样的 log 概率变化就能让 loss 饱和，所以 policy 只需要离 ref 走一小步就停了，**KL 约束更强**；β 越小，要改很多才能把 loss 压下去，policy 离 ref 越远。这和第 1 步 RLHF 目标里 β 是 KL 系数的意思一致。常用范围是 0.1–0.5。
   
2. **reference model**：
   - MiniMind 的 ref model 从哪个权重来？为什么必须冻结？如果去掉 ref（等价于 `π_ref` 是均匀分布），loss 会变成什么？会出什么问题？
   
     full_sft来的；ref不训练啊，那就冻结了；拿掉ref loss就变成了单纯提高policy的chosen和rejected差异，相当于没有了kl散度那一项，可能会完全遗忘之前的知识

     **补充**：方向对，原因再说准一点：
     - **为什么冻结**：ref 是 KL 约束的「锚点」。如果 ref 也跟着更新，锚点会随 policy 一起移动，约束等于不存在。所以「ref 不训练」是设计要求，不是顺手的选择。
     - **去掉 ref 后的 loss**：`−log σ(β·[log π(y_w) − log π(y_l)])`，只看 policy 自己对两个回答的排序。会出两个问题：
       1. 没有锚点，最省事的降 loss 办法是把 rejected 的概率压到接近 0，模型会退化（今天 lr=1e-6 已经出现了一部分这种现象）；
       2. ref 还起到**扣除基线**的作用：一条回答本身就长、或者包含罕见词，它的 log π 天然就低，这和好坏无关。用 `log π − log π_ref` 只看「训练改变了多少」，把这种固有差异扣掉。去掉 ref 后，长度之类的因素会直接混进偏好信号。

   - 训练时显存里有几份模型？和 SFT 比，DPO 每一步多做了什么计算？有什么办法省掉 ref 的开销（提示：提前算好）？
   
     显存里有ref模型和policy模型，和dpo相比，每一步ref要前向输出；省掉ref开销，不可能吧，总要算的吧

     **补充**：前两问对，第三问是可以省的：
     - **多出的计算**：每对样本要算 chosen 和 rejected 两条序列，所以 policy 的前向和反向都是 SFT 的两倍长度；另外 ref 还要对这两条序列各做一次前向（不需要反向）。显存里是两份完整权重，但 ref 没有梯度和优化器状态，比 policy 小得多。
     - **提前算好**：ref 冻结、数据固定，所以每一对的 `log π_ref(y_w)` 和 `log π_ref(y_l)` 是**常数**。训练前先离线跑一遍 ref，每对只存两个浮点数，训练时就只需要 policy，ref 不用放进显存。TRL 的 `DPOTrainer` 有 `precompute_ref_log_probs` 选项。（MiniMind 的 DPODataset 每次随机去掉空 `<think>`，同一条样本两次编码可能不同，严格来说要先把这个随机性固定住。）
     - **LoRA 的做法**：policy 是「基模 + LoRA」，关掉 adapter 就是 ref，显存里只需要一份基模权重。
   
   - 为什么 chosen 和 rejected 要 `cat` 成一个 batch 一起前向，而不是分两次？
   
     一个batch提高计算效率啊，分两次前向更慢

     **补充**：对。一次前向是更大的矩阵乘法，GPU 利用率更高，kernel 启动和权重读取也只有一次。DPODataset 把 chosen 和 rejected 都 pad 到同一个 `max_length`，所以能直接 cat。代价是峰值显存翻倍；显存不够时分两次前向结果完全一样，只是更慢。`dpo_loss` 靠「前一半 chosen、后一半 rejected」这个约定拆开，所以 cat 的顺序不能错。
   
3. **实验**：
   - 两组学习率下，chosen reward、rejected reward、margin、acc 各怎么变？loss 从 ln2 降到了多少？
   
     |         | loss          | chosen reward   | rejected reward | acc         |
     | ------- | ------------- | --------------- | --------------- | ----------- |
     | lr=4e-8 | 0.663 → 0.615 | -0.011 → +0.120 | -0.093 → -0.090 | 0.69 → 0.71 |
     | lr=1e-6 | 0.644 → 0.495 | -0.029 → +0.137 | -0.216 → -0.784 | 0.68 → 0.69 |

     **补充**：表里是前 10% 和后 10% 记录点的平均值。从表里还能读出三件事：
     - **margin**：lr=4e-8 从约 0.08 到 0.21，lr=1e-6 从约 0.19 到 0.92。lr=1e-6 的 margin **几乎全部来自 rejected 下降**（−0.22 → −0.78），chosen 只涨了 0.17。
     - **loss** 是从第 0 步的 ln2 = 0.693 开始降的，不是从 0.66。
     - **acc 几乎没涨**（0.68 → 0.69），这个最重要：1 个 epoch 里，每一步日志都是在**还没训练过的 batch** 上、更新前算的，相当于滚动验证集。练习 3 在训练过的 32 对上 acc 是 0.84，在新数据上只有 0.69，说明 margin 主要是在记住训练过的偏好对，**泛化很弱**。
   
   - 练习 3 里 chosen 的 log π 是升了还是降了？如果 chosen 和 rejected 的概率**一起下降**，DPO loss 还能变小吗？这说明 DPO 优化的到底是什么？
   
     降了好像，能变小，因为dpo优化的就是margin是chosen和rejected的差

     **补充**：结论对，数字要看准：lr=1e-6 时 chosen 的 log π **平均上升了 0.98**，但 **56% 的 chosen 概率是下降的**。平均值被少数大幅上升的样本拉高，多数样本其实在降；lr=4e-8 时也有 53% 在降。
     DPO 优化的是**相对 ref 的 margin**，只要 rejected 降得比 chosen 快，两个一起降 loss 也能变小。它不保证 chosen 本身的概率上升。这在文献里叫 **likelihood displacement**（似然位移），是 DPO 的已知问题：chosen 和 rejected 往往很像，压低 rejected 时会连带压低 chosen，被挤出来的概率质量可能流到两者之外的回答上。常见的修正是在 DPO loss 上加一项 chosen 的 SFT loss（如 RPO），或者用 DPOP 这类对 chosen 概率下降加惩罚的变体。
   
   - MiniMind 为什么默认用 4e-8 这么小的学习率（脚本注释怎么说的）？lr=1e-6 的模型生成有没有变差？
   
     说要防止遗忘；没有明显变好反正

     **补充**：第二问其实是**明显变差了**，不只是「没变好」：推荐编程书那题同一本书重复 5 遍，吵架那题「沟通不畅」重复 4 遍，SFT 在这两题上都是正常的。这正好接上一题：rejected 的概率被压下去，chosen 一半也在降，挤出来的概率质量流到了重复、高频的模式上。64M 的小模型尤其脆弱。
     4e-8 则是另一个极端：生成和 SFT **逐字相同**，权重变化太小，贪心解码时每一步的 argmax 都没变。所以学习率太小等于没训练，太大会破坏模型，DPO 的 lr 通常比 SFT 小 1–2 个数量级（大模型常用 5e-7 左右），而且要和 β 一起调。
   
   - 生成对比里，DPO 和 SFT 的差别明显吗？如果不明显，可能是什么原因（数据、模型规模、学习率、β）？
   
     低学习率下不明显，高学习率略微明显一点，但是没有明显的质量改进，我觉得最大的可能是模型的规模和数据的规模不够，大模型需要scaling

     **补充**：模型规模是一个原因，但还有几个更具体的：
     - **数据是 off-policy 的**：chosen 和 rejected 都是更大的模型写的，远超 64M 模型的能力，也不是它自己会生成的分布。模型学到的是「在别人写的两段文字之间排序」，很难迁移到自己生成时的行为。
     - **语言不匹配**：数据约一半是英文，而 MiniMind 的 SFT 主要是中文。唯一变好的恰好是英文咖啡题（lr=1e-6 至少给出了 steps 结构），但只有一题，不能下结论。
     - **超参**：4e-8 太小，1e-6 太大；β 和 epoch 都没调。
     - **泛化**：上面说过，新数据上的 acc 几乎没涨，说明偏好信号本身就没学到多少。
     DPO 在实践中主要改**风格和偏好**（更有帮助、更安全、格式更好），很难提升模型的基础能力；基础能力不够时，这种调整也体现不出来。
   
4. **和主项目的联系**：
   - DPO 是 off-policy 还是 on-policy？它的数据从哪来？Day 18 要学的 GRPO 呢？
   
     Off-policy，数据从数据集来，grpo是on-policy的

     **补充**：对。off-policy 的意思是训练数据不是当前 policy 采样出来的，所以存在分布偏移：模型可能永远不会生成数据里的 chosen，也就学不到「自己犯的错」该怎么改。GRPO 每一步都用当前模型对同一题采样 G 个回答、打分、更新；严格说采样用的是更新前的旧 policy，所以要用重要性比率和 clip 修正，但数据始终来自模型自己。也有折中的 **online / iterative DPO**：每轮用当前模型采样、打分组成新的偏好对，再做 DPO。
   
   - 主项目做数学题 + 工具调用，为什么选 GRPO 而不是 DPO？（提示：reward 从哪来、能不能自动判对错、要不要人工偏好数据）
   
     数学题的正确性本身就是明确的reward信号，工具调用也是，可以自动判对错，不需要人工做偏好数据集

     **补充**：对，这是最核心的一条（可验证奖励，RLVR）。再补三点：
     - **探索**：工具调用的轨迹（什么时候调用、代码出错后怎么修）只能由模型自己试出来。on-policy 采样能发现数据里没有的策略，off-policy 的 DPO 做不到。
     - **信号利用率**：GRPO 用组内 G 个回答的相对得分算 advantage，每个样本都提供信号；DPO 一次只用一对，还要专门构造对。
     - **其实也可以用 DPO**：对每题采样多个回答，按对错配成 (对, 错) 对，做 iterative DPO。这是一个合理的对照，但通常不如在线 RL；而且多轮轨迹里有工具返回的 token，偏好对的构造和 loss mask 都更麻烦。
   
   - 面试高频：DPO 和 PPO 的区别（几个模型、要不要 reward model、要不要采样、稳定性）；β 的作用；DPO 的常见问题（chosen 概率下降、过拟合偏好数据、长度偏差）。

     **参考答案**：

     **DPO 和 PPO 的区别**

     | | PPO（RLHF） | DPO |
     |---|---|---|
     | 训练流程 | 先用偏好数据训 reward model，再用 RL 优化 policy | 直接在偏好数据上优化 policy，一个阶段 |
     | 显存里的模型 | 4 个：policy、ref、reward model、critic（value model） | 2 个：policy、ref（ref 的 log 概率还能提前算好） |
     | 是否采样 | 要，每步用当前 policy 生成回答，on-policy | 不要，用固定数据集，off-policy |
     | 目标 | `max E[r] − β·KL(π‖π_ref)`，用 clip 的 policy gradient 优化 | 同一个目标的闭式解代入 Bradley-Terry 后得到的分类 loss |
     | 稳定性和成本 | 超参多（clip、GAE、KL 系数、critic 学习率），容易不稳，生成很慢 | 像 SFT 一样简单稳定、便宜 |
     | 上限 | 能探索，reward model 能泛化到新回答，效果上限更高 | 受限于偏好数据的分布，没有探索 |
     | 典型问题 | reward hacking、训练崩溃 | 过拟合偏好对、chosen 概率下降、分布偏移 |

     一句话：**DPO 把 RLHF 的「训 reward model + RL」换成了一个监督学习的分类 loss**，代价是丢掉了在线采样和探索。

     **β 的作用**
     - 理论上是 RLHF 目标里的 KL 系数：β 越大，policy 越贴近 ref；β 越小，越能偏离 ref 去拟合偏好。
     - 在 loss 里，它是 log 概率比的缩放：β 大时 loss 很快饱和，已经分开的样本梯度很快接近 0，policy 走一小步就停（练习 2）。
     - 太大：几乎学不到东西；太小：过度优化，偏离 ref、过拟合偏好对、生成退化。常用 0.1–0.5，要和学习率一起调。

     **DPO 的常见问题和对策**
     1. **chosen 概率下降**（likelihood displacement）：loss 只要求 margin 变大，两个概率可以一起降。今天 lr=1e-6 时 56% 的 chosen 概率下降，生成出现重复。对策：加 chosen 的 SFT/NLL loss（RPO），或者用 DPOP 等对 chosen 下降加惩罚的变体。
     2. **过拟合偏好数据**：偏好对通常只差一点点，模型可以把 margin 推得很大而不学到泛化的偏好。今天训练集上 acc 0.84、新 batch 上只有 0.69。对策：小学习率、1–2 个 epoch、留验证集看 reward acc、IPO（把 logistic loss 换成平方 loss，限制 margin 不无限增长）。
     3. **长度偏差**：人类和 AI 标注者往往偏好更长的回答，DPO 会学成「越长越好」；而且 log π 是求和，长度本身就影响 margin。对策：数据层面平衡长度（今天这份数据 chosen 更长的只占 47.5%，没有这个问题），或者用 SimPO / R-DPO 这类按长度归一化、加长度惩罚的变体。
     4. **off-policy 分布偏移**：偏好数据不是当前模型生成的，学到的排序未必能迁移到模型自己的生成。对策：on-policy / iterative DPO，用当前模型采样后再标注偏好。

     **补充几个常被追问的**
     - **为什么 log π 是求和不是平均**：`log π(y|x)` 按定义就是每个 token log 概率之和（概率连乘取 log）；用平均就不再是推导里的那个量了。代价是长度会影响 margin，SimPO 就是改成平均并去掉 ref。
     - **DPO 有没有 reward model**：没有显式的，但隐式 reward `β·log(π/π_ref)` 可以拿来给任意回答打分，所以论文说「你的语言模型其实就是一个 reward model」。
     - **DPO 和 GRPO**：GRPO 仍然是 RL，on-policy 采样，用组内相对得分代替 PPO 的 critic，适合可验证奖励（数学、代码）；DPO 不采样，适合有人工偏好对、没有自动判分的场景（风格、安全、有用性）。

## 今天卡住的地方

- `logits_to_log_probs`：不清楚 `gather` 在取什么。它在每个位置的 V 个 log 概率里，按 label 取出正确 token 那一个；乘 mask 求和后就是整条回答的 `log π(y|x)`。SFT 的 `cross_entropy` 内部做的是同一件事，只是被封装起来了。
- 训练开始时的 reward 和 loss：policy 和 ref 是同一份权重，reward 严格等于 0，loss 严格等于 ln2；日志第一条已经是训练了 20 步之后的值。
- 「chosen 的概率平均上升」和「多数 chosen 的概率下降」可以同时成立：平均值会被少数样本拉高。DPO 只保证 margin，不保证 chosen 的绝对概率。

## 明天要补的
