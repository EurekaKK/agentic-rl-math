# Day 45：合成轨迹冷启动 SFT 三次失败，以及转向 C 的理由

日期：2026-11-30。硬件：L4 24G（用户浏览器创建的 runtime）。

## 0. 一句话

用强模型（deepseek-v4.1-flash）合成的 4044 条 ReAct 轨迹做全参 SFT，**三次尝试都没能让
模型发出 `<tool_call>`**（评测/探针里工具调用率始终 0）。排除了训练器 bug、loss mask bug、
模板 bug 之后，判断是「用 4000 条合成轨迹冷启动教 1.7B 发一个特殊 token」这件事本身太脆弱，
于是改为 **C 路线：拿已经会调工具的 E8 权重当初始点，只学「不该调时别调」**。

## 1. 三次实验

| # | 数据 | 超参 | 结果 |
|---|---|---|---|
| 1 | 老师轨迹 4044 条（无 think 块） | lr 5e-5, 2 epoch, no-call 31% | 三格评测调用率 **0.00**（musttool 33.0 / GSM8K 65.8 / MATH 36.4） |
| 2 | 同上 + 调用轮补 think 块 | lr 5e-5, 2 epoch | 本地冒烟 **0/5**；teacher-forced loss 0.71，连训练目标都复现不了 |
| 3 | no-call 降到 15% | lr **2e-4**, 3 epoch | 训练中探针 step 40/60/80/100/120 全是 **0/3**，loss 4.33→3.91，停训 |

## 2. 数据本身是好的（这部分不要怀疑）

合成管线（`scripts/synth_teacher_traces.py`，老师 = deepseek-v4.1-flash + reasoning_effort=high
+ function calling，工具是真跑沙箱）：

| 文件 | 条数 | 格式违规 | 调用分布 | 模式 |
|---|---|---|---|---|
| teacher_gsm8k | 1842 | 0 | 0次 581 / 1次 1213 / 2次 48 | verify 1290, no-call 552 |
| teacher_math | 2203 | 0 | 0次 685 / 1次 1448 / 2次 67 / 3次 3 | verify 1542, no-call 661 |

- 合计 4045 条，8.71M tokens ≈ ¥14
- 判分口径：只保留最终答案判对的轨迹
- `no-call` 模式里仍然调了工具的：**0 条**
- Qwen3 chat template 渲染 ✅（`<tool_call>` 与 `<tool_response>` 都在正确位置）
- `<tool_call>` token 在 loss 内：抽查 40/40 行都是

## 3. 排查过程中挖出的三个真 bug

### 3.1 训练日志的 loss 少乘了 `grad_accum`

```python
loss = masked_lm_loss(...) / args.grad_accum   # 已经除了 8
running += float(loss.item())                  # 没还原
print(running / args.log_every)                # 显示值比真实小 8 倍
```

日志写 `loss 0.26`，**真实是 2.1**。我因此一度以为模型收敛了，实际只从 7.8 降到 2.1。
已修（`running += loss.item() * grad_accum`）。

### 3.2 训练与推理的 think 块结构不一致

Qwen3 的 chat template 只给**最后一条** assistant 自动加 `<think>\n\n</think>\n\n`；
中间的调用轮不加。而评测/RL 生成时一定预填这个块。于是：

- 训练里模型看到的是 `assistant\n<tool_call>`（调用轮）
- 推理时它必须从 `</think>\n\n` 之后续写——这个位置训练里只在「给出最终答案」时见过

⇒ 模型学会「一律直接作答」。修法：调用轮显式带 think 块。模板对非最后一条 assistant
只在 `reasoning_content` 非空时才渲染 think，所以 prelude 里放一个空格：
`<think>\n \n</think>\n\n`。验证：训练渲染变成 `assistant\n<think> \n</think>\n\n<tool_call>`，
生成提示停在 `assistant\n<think></think>\n\n`，续写点一致。

### 3.3 我自己的探针在 system 提示里定位到了 `<tool_call>`

`ids.index(token)` 找到的是 **system 段里**工具说明中的 `<tool_call></tool_call>` 示例，
不是模型的调用。导致「训练前 0/8、训练后 0/8」这种假数据。改成「assistant 轮之后的第一个」。

## 4. 验证过「不是 bug」的部分

| 检查 | 结果 |
|---|---|
| 自定义 `masked_lm_loss` vs HF 标准 loss | 数值完全一致（11.404911 两者相同） |
| 梯度覆盖 | 100% 参数有非零梯度（含 embedding / lm_head / 首末层） |
| `gradient_checkpointing` 是否吃掉梯度 | 开/关对比：梯度范数完全相同 |
| 调用 token 是否在监督集 | 40/40 行都在 |
| 权重是否拉回的是新模型 | md5 与远端一致 |
| 训练数据是否是同一份 | md5 一致 |

## 5. 为什么失败（推断，写下来给面试讲）

1. **这是一个单 token 的决策**：`<tool_call>` 是特殊 token，要在特定位置压过 base 的先验。
   242–363 步、3000 条样本给出的更新量不够；loss 从 4.3 降到 3.9 就说明学习很慢。
2. **正负样本在同一位置竞争**：每个 assistant 轮的开头都在同一个位置做决定，
   「调」和「不调」两种续写共享该位置，模型倾向多数派（答案轮 token 更多）。
3. **bf16 全参 + AdamW 无 fp32 master weight**：更新量在 bf16 下会被舍入掉一部分，
   fp32 参数（27 GB）在 22 GB 的 L4 上放不下，加 master copy（20.4 GB）也很紧。
4. **合成轨迹的形态太单一**：老师的调用轮基本是「空 content + 一次调用」，
   缺少「先推理一句、再决定调、拿到数继续」的自然过渡，学到的条件分布很窄。

## 6. 转向 C：拿 E8 当初始点，只学减法

**理由**：E8 已经证明「会调工具」是能训出来的（musttool 99.5%、GSM8K 68.7%、MATH 52.8%，
调用率 1.00）。它唯一没做到的是「不该调时别调」。而这件事是**减法**，不需要从零学格式，
也就不必和 base 的先验对抗。

**设计**（`scripts/colab/run_c.sh`）：

| 项 | E8 | C |
|---|---|---|
| 初始权重 | base | **E8 的 global_step_100** |
| `SELECTIVE_REWARD_WEIGHT` | 0.2 | **1.0**（与「答对 +1.0」同级） |
| `SELECTIVE_PENALTY_RATIO` | 1.0 | 1.0 |
| 步数 | 140 等效 | 100 |
| 数据 | mix（musttool 30%） | 同 |

**预注册判据**：`easy`/`big_mul` 的调用率从 1.00 降到 0.9 以下，且 musttool 总分 ≥ 95%、
GSM8K ≥ 63%（允许 −5 点的容差）。达不到就说明「标量奖励塑形教不出选择性」这个结论
在 1.0 量级上也成立，直接写进 limitations 收工。

## 6.5 又一个坑：3.2 GB 权重的分块上传在 377 MB 处 BrokenPipe

往远端传 E8 权重时用 30 MB 一块，传到第 13 块左右 `BrokenPipeError`，**留下一个 377 MB 的截断
model.safetensors**；而 `run_c.sh` 没校验大小就开训，verl 直接报
`safetensors ... incomplete metadata, file not fully covered`。

修法三条：
1. 块缩到 **8 MB**（大请求被中间代理掐断的概率明显下降）；
2. 每块**最多重试 3 次**，仍失败就退出，不要留下截断文件；
3. 上传完**比对 remote/local 字节数**，不一致直接中止。

实测 8 MB × 411 块，速率约 1.1 MB/s，3.3 GB 约 50 分钟。

## 7. 工程收获（这些会留在仓库里）

- `scripts/synth_teacher_traces.py`：老师模型合成管线，8 线程并发，分层 mix，内建格式校验
- `scripts/validate_sft_data.py`：格式不变量 + 调用分布 + chat template 对齐
- `sft_tool.py --probe-every`：**训练中每 20 步直接生成 16 token 看有没有 `<tool_call>`**，
  不再靠 loss 猜。这次就是靠它及时止损（第 120 步还是 0/3 就停了）
- `run_s3_teacher.sh` 每次重传代码包：只判目录存在会让远端一直跑旧脚本，
  这次直接 `unrecognized arguments` 报错
- `pgrep -f xxx` 会匹配调用者自己的命令行：必须写 `pgrep -f "[x]xx"`
  （这个坑让收尾延迟了半小时，数据早就跑完了却一直以为在运行）

## 8. C 实际开跑记录（2026-11-30 23:53 起）

| 项 | 值 |
|---|---|
| 初始权重 | E8 `global_step_100`（已推到 Drive：`agentic_rl/hf/e8_sel140mix_step100/`，3.3 GB） |
| `SELECTIVE_REWARD_WEIGHT` | **1.0**（与「答对 +1.0」同级） |
| `SELECTIVE_PENALTY_RATIO` | 1.0 |
| 步数 | **30**（原计划 100） |
| 卡 | L4 22 GB（用户浏览器创建） |

**为什么从 100 步降到 30 步**：L4 上实测 **8–10 分钟/步**（step1 526 s、step2 486 s），
100 步要 13.7 小时；30 步约 4.7 小时。对照组 E8 在 G4 上是 143 s/步（硬件差 3.5 倍）。
30 步足够看出 `easy`/`big_mul` 的调用率有没有开始下降——这才是 C 要回答的问题。

**顺带解决的老问题**：这台 runtime 是浏览器创建的，用户挂了 Drive，于是把 E8 权重和
老师合成的 4044 条轨迹一次性推到了 `MyDrive/agentic_rl/{hf/e8_sel140mix_step100,sft_data}`。
以后换卡直接从 Drive 拉（90 秒），不用再花 50 分钟做本地上传。

**大文件上传的坑**（这次踩到）：30 MB 一块传到 377 MB 处 `BrokenPipe`，留下截断文件，
脚本没校验就开训 → `safetensors ... incomplete metadata`。已改：8 MB 一块、每块重试 3 次、
传完比对 remote/local 字节数。

## 9. C 的结果：第三档惩罚，选择性依然为零（2026-12-02）

配置：起点 = E8 `global_step_100`，`SELECTIVE_REWARD_WEIGHT=1.0`（与「答对 +1.0」同级）、
`PENALTY_RATIO=1.0`、20 步、L4、mix 数据（musttool 30%）。

| 指标 | E8（w=0.2, 140 步等效） | **C（w=1.0, 20 步）** | 预注册判据 |
|---|---|---|---|
| musttool 200 总分 | 99.5% | **99.5%** | ≥95% ✅ |
| **`easy` 调用率** | 1.00 | **1.00** | **<0.9 ❌** |
| **`big_mul` 调用率** | 1.00 | **1.00** | **<0.9 ❌** |
| GSM8K 全量 1319 | 68.7% | **72.7%** | ≥63% ✅ |

**判据不成立。** 三档惩罚强度放在一起：

| 惩罚强度 | `easy` 调用率 | musttool | GSM8K |
|---|---|---|---|
| 0.05（旧 `w/4`，sel140mix） | 1.00 | 99.0% | 63.7% |
| 0.20（E8） | 1.00 | 99.5% | 68.7% |
| **1.00（与答对同级，C）** | **1.00** | **99.5%** | **72.7%** |

⇒ **加大惩罚只提升「用工具的准确性」，从不改变「用不用工具」。** 20 步就把 GSM8K 从 68.7 提到 72.7，
说明这个奖励在「该调时调对」上更强；但它压不住「不该调也调」，因为调用的期望收益
（可能算对，+1.0）仍然高于惩罚的确定损失。

**为什么这是可信的负结论**（而不是"没训够"）：
1. 惩罚从 0.05 → 1.00 是 20 倍，`easy` 的 25% 过度调用一次都没动；
2. 同期 GSM8K 涨了 4 点、musttool 保持 99.5% —— 说明梯度确实在流动、模型确实在学，只是学的是别的；
3. 三个量级分布在两次独立训练（E8 在 G4、C 在 L4）上，不是同一次 run 的抖动。

## 10. C 的流程：这次终于没有白等

上一次（12-02 早上）的教训是「训练跑完了，但没人去取结果，机器空转 4 小时后被回收」。
这次改了两个地方，效果直接可见：

| 改动 | 作用 |
|---|---|
| 远端链式合并：`train_colab.sh ; verl.model_merger merge`，完成写 `chain_<run>.done` | 训练一结束，3.4 GB HF 权重就已经在远端磁盘上，谁什么时候拉都不会丢 |
| Orca automation 每 10 分钟跑一趟 `pull_c.sh`（单趟、幂等、几分钟返回） | 拉权重 → 启动评测 → 下一趟收结果 → 写 SUMMARY → 删实例；每次都是新进程，不依赖任何长驻脚本 |

最终：20 步训练 + 两格评测全部完成，权重（3.2 GB）和 1519 条明细都回到了本地，
实例已释放，automation 已停用（precheck 判据达成）。
