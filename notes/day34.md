# Day 34：奖励塑形消融——前置数据、指标口径与上机清单

> 状态：本地设计与前置数据分析已完成（2026-11-19 深夜），**实验未上机**。
> 数据源全部是盘上已有的全量评测明细，没有一条是新跑的。

## 0. 一句话结论

`w_tool=0` 那一组的 140 步数据**已经在手上**（Day 33 的 step140 全量评测），所以 Day 34 只需要新跑 `w_tool=0.1` 一组。
而下面的失败模式定量说明：加工具奖励最可能买到的是「更强的调用习惯」，不是「更高的准确率」——所以判决重点必须放在 **reward hacking 的可观测指标**上，而不是「加了奖励分数有没有涨」。

---

## 1. 前置数据：把 1819 道错题拆成四类

数据：`results/colab/results/tool_{gsm8k,math}_global_step_{40,100,120,140}.jsonl`（GSM8K 1319 + MATH-500 500，全量）。

四类的判定规则（可直接从 jsonl 自动判，无需重跑模型）：

| 类别 | 判定 | 含义 |
|---|---|---|
| `tool_wrong` | `correct=False` 且 `num_tool_calls>0` 且非截断/非轮数打满 | 工具调了、代码跑通了，但答案错 → 读题/建模错 |
| `no_tool_wrong` | `correct=False` 且 `num_tool_calls==0` | 该调没调，纯脑算错 |
| `max_turns` | `error=="max_turns"` | 4 轮打满仍在试（多为连续报错重试） |
| `truncated` | `finish_reason=="length"` | 单轮生成撞 1024 token 上限被截断 |

**GSM8K（n=1319）**

| ckpt | acc | tool_wrong | no_tool_wrong | max_turns | truncated |
|---|---|---|---|---|---|
| step 40 | 51.5% | 589 | 33 | 14 | 4 |
| step 100 | 61.3% | 416 | 73 | 17 | 5 |
| step 120 | 63.4% | 390 | 80 | 9 | 4 |
| **step 140** | **67.2%** | **337（78%）** | **84（19%）** | **9（2%）** | **3（1%）** |

**MATH-500（n=500）**

| ckpt | acc | tool_wrong | no_tool_wrong | max_turns | truncated |
|---|---|---|---|---|---|
| step 40 | 43.2% | 174 | 40 | 36 | 34 |
| step 100 | 48.2% | 130 | 52 | 32 | 45 |
| step 120 | 49.0% | 134 | 54 | 24 | 43 |
| **step 140** | **52.4%** | **120（50%）** | **63（26%）** | **20（8%）** | **35（15%）** |

两条可以直接写进论文的结论：

1. **GSM8K 上 78% 的错题是「工具用了但还是错」**，且这批题的代码执行是成功的——说明瓶颈在**读题与建模**，不在工具与算力。加 tool reward 对这类错误**在结构上无效**。
2. **MATH 上有 15% 的错题是纯工程损耗**（35 条单轮截断 + 20 条轮数打满，合计 55/238）。这部分是纯配置问题，不需要训练就能回血。

---

## 2. 交叉表：工具 RL 到底在哪赢、在哪输

同一批题、同一套判分，逐题对齐（`id` 对齐，1319/1319、500/500 全部命中）。

**GSM8K：带工具 GRPO(140) vs 纯推理 GRPO(500)**

| | 数量 | 占比 |
|---|---|---|
| 两者都对 | 817 | 61.9% |
| **仅纯推理对（工具 RL 弄坏）** | **280** | **21.2%** |
| 仅工具 RL 对（工具 RL 独赢） | 69 | 5.2% |
| 都错 | 153 | 11.6% |

净亏 **211 题**。MATH-500 同口径：都对 224、仅纯推理对 89、仅工具 RL 对 38、都错 149，净亏 **51 题**。

**再看这 280 道「被弄坏」的题在工具 RL 下的表现**：83%（232/280）仍然调了工具，平均 0.94 次调用、1.91 轮——也就是说**它们不是被「少调工具」坑的，是被「调了工具仍然读错题」坑的**。
对照那 69 道「独赢」的题：71%（49/69）调了工具、平均 0.71 次调用——**工具 RL 的独家胜利并没有集中在「更依赖工具」的题上**。

这直接推翻了「工具 RL 的差距靠多调工具就能补回来」这个朴素假设，也是 Day 34 设计成「稀疏工具奖励」而不是「更大奖励」的理由。

---

## 3. 抽样人工复核（step140 GSM8K，tool_wrong 类，逐条看的 6 条）

| id | gold | 模型答案 | 错误性质 |
|---|---|---|---|
| 2 | 70000 | 149500 | 把「150% 涨幅」算成「15%」——**读题错**，算术无误 |
| 4 | 20 | 6 | 投喂量分配理解错——**建模错** |
| 7 | 160 | 240 | 「40% 处开始减速」的基准搞错——**读题错** |
| 8 | 45 | 280 | 问「离家多远」却算了「总路程」——**题意错** |
| 11 | 694 | 204 | 只算了 donuts，漏掉另外两类糕点——**漏条件** |
| 14 | 60 | 60% | 求「人数」却输出百分比——**单位/对象错** |

6/6 全部是「式子错、工具忠实地算对了错的式子」。这正好复现 Day 19 在 0.5B 上的发现（`notes/day19.md`：**工具不修正错误计划**），只是现在有了全量证据链：**1.7B + 140 步 RL 依然没学会读懂题，只学会了写对代码**。

---

## 4. Day 36 案例分析骨架（四类 + 抽样清单）

| 类 | 定义 | 自动判定 | 规模（GSM8K step140） | 人工复核什么 |
|---|---|---|---|---|
| **A 读题/建模错** | 调了工具、代码成功、答案错 | `tool_wrong` | 337 | 标出错在哪个条件（漏条件/比例基准/问句对象） |
| **B 盲信工具输出** | 工具给出数值，模型直接抄，无二次校验 | 从 `tool_wrong` 里筛：答案数值出现在 observation 中 | 待标注（A 的子集） | observation 里的数与最终 boxed 数是否一致 |
| **C 该调没调** | 纯文字推算，出错 | `no_tool_wrong` | 84 | 是否其实需要多步算；是否属于「简单题」误判 |
| **D 预算耗尽** | 4 轮打满 / 单轮截断 | `max_turns` / `truncated` | 9 + 3 | 是「报错后不会修正」还是「题太长」 |

抽样命令（每类 10 条，导成人工可读文本）：

```bash
source .venv/bin/activate
python - <<'PY'
import json, itertools
rows=[json.loads(l) for l in open('results/colab/results/tool_gsm8k_global_step_140.jsonl')]
num=lambda x: int(float(x or 0))
def cls(r):
    if r['correct']: return None
    if r.get('finish_reason')=='length': return 'D_trunc'
    if r.get('error')=='max_turns': return 'D_maxturns'
    return 'A_tool_wrong' if num(r.get('num_tool_calls'))>0 else 'C_no_tool'
buckets={}
for r in rows:
    k=cls(r)
    if k: buckets.setdefault(k,[]).append(r)
for k,v in buckets.items():
    print('='*20,k,len(v))
    for r in v[:10]:
        print(f"id={r['id']} gold={r['gold']} calls={r['num_tool_calls']} turns={r['num_turns']}")
        print('  TAIL:', r['response'][-260:].replace('\n',' '))
PY
```

**Day 36 的交付物定成**：每类 10 条、给出「错误发生在哪一步」的一句话标注 + 一张「四类错误随 step 演化」的表（已有数据，直接算），论文里就是一张失败模式图。

---

## 5. Day 34 消融设计（判定标准先写死，避免事后编故事）

| 组 | 工具奖励 | 数据来源 | 备注 |
|---|---|---|---|
| G0 | `w_tool=0.0` | **已有** Day 33 step140 全量评测 | 不需要重跑 |
| G1 | `w_tool=0.1` | 新跑 140 步 | 唯一新增开销 |

奖励定义（`src/agentic_rl/rewards/verl_reward.py`）：
`score = 1.0 × acc + 0.1 × fmt + w_tool × tool_used`，其中 `tool_used = 1.0` 当且仅当整条轨迹至少有 1 次真实 `exit_code=0`（按「有没有」而非次数），并上报 `tool_used` / `tool_calls_obs` / `tool_successes`。

**为什么取 0.1**：格式分 0.1 已经验证不会抢答对的主信号（Day 23）；`tool_used` 也取 0.1 时，一次成功调用最多等价于一次格式正确，不足以驱动「无意义调用」。若想看更强的诱导，再加一组 0.2 作为上界（预算允许才跑）。

**预注册假设与判决线**（训练前写死，跑完只做核对）：

- **H1（主）**：`w_tool=0.1` 会显著抬高调用率（GSM8K 均值 0.78 → ≥1.0），但 **acc 变化 ≤ ±1.5 点**（即视为无提升）。
- **H2（hacking）**：会出现过度调用迹象——`calls≥3` 占比从基线（GSM8K 1.0% / MATH 5.8%）上升，且 GSM8K 上 `tool_used_wrong` 的比例不下降（基线 337/433 = 78%）。
- **H3（副作用）**：MATH 上调用率上升可能反而降分——多轮工具输出挤占 3072 总长度预算，触发更多单轮截断（基线 35 条）。

**判决**：H1+H2 成立 → 结论写成「稀疏工具奖励无效且诱发过度调用」。这个结论比「加了奖励更好」值钱得多，因为它和 ReTool 的「先 SFT 冷启动再 RL」路线互相印证：缺的是轨迹质量，不是奖励强度。

---

## 6. 观测指标表（上机前钉死，训练时就要采集）

| 侧 | 指标 | 来源 | G0 基线（step140） | H2 成立的信号 |
|---|---|---|---|---|
| 训练 | `reward` 首尾 20 步均值 | `plot_training.py` | 0.157 → 0.262 | 升但评测不升 |
| 训练 | `entropy` / `kl_loss` | 同上 | 0.055 → 0.082 / 0.001–0.006 | 熵塌缩 |
| 训练 | `resp_len` / `turns` | 同上 | 433 → 455 / 4.45 → 3.76 | turns 回升 |
| 训练 | `tool_used` 上报比例 | `reward_extra_info` | 需冒烟先确认字段 | 快速贴近 1.0 |
| 训练 | `tool_calls_obs` 分布 | 同上 | 待记录 | 长尾变厚 |
| 评测 | acc（GSM8K / MATH） | `eval_react.py` | 67.2% / 52.4% | 不升 |
| 评测 | 平均调用 / 轮数 | 同上 | 0.78 / 0.88、1.77 / 1.84 | 调用涨 |
| 评测 | `calls≥3` 占比 | 本文 §1 脚本 | 1.0% / 5.8% | 明显上涨 = hacking |
| 评测 | `no_tool` 占比 | 同上 | 25.5% / 33.6% | 下降（说明失去选择性） |
| 评测 | `tool_used_wrong` | 同上 | 337 / 120 | 不降 |
| 评测 | `max_turns` + `truncated` | 同上 | 9+3 / 20+35 | 上升 = 副作用 |

**冒烟必须先做的一件事**：确认 `tool_used` / `tool_calls_obs` / `tool_successes` 三个字段真的出现在 reward 日志里。Day 33 §4 只写了「会向 `reward_extra_info` 上报」，没验过在训练日志中的落点——这是这次上机前唯一的未知项。

---

## 7. 上机命令

### 7.1 Colab（L4 24G，单卡，推荐先跑这组）

```bash
# RUN 必须换名！否则 RESUME_FROM_DRIVE 会去拉主实验 grpo_tool 的 step140 断点
RUN=grpo_tool_wtool01 STEPS=140 TRAIN_BS=32 SAVE_FREQ=25 TOOL_REWARD_WEIGHT=0.1 \
  bash /content/agentic_rl/scripts/colab/train_colab.sh
```

成本：~600 s/步 × 140 ≈ **23 小时**（L4 实测，Day 32）。要分 2–3 段跑，每段从合并后的 HF 权重重启（内存墙，见 Day 33 §5.3）。

### 7.2 2×4090（48G×2，付费，约 12 小时）

```bash
SESSION=grpo_tool_w01 OUT_DIR=/root/checkpoints/grpo_tool_w01 \
TOOL_REWARD_WEIGHT=0.1 STEPS=140 \
  bash scripts/cloud/train_tool.sh
```

### 7.3 评测（全量，与主实验同口径）

```bash
MAX_TURNS=4 bash scripts/colab/eval_colab.sh        # Colab
# 或本地对合并后的权重：
python scripts/eval_react.py --model <merged_hf_dir> --max-turns 4 \
  --dataset gsm8k --out results/day34/tool_w01_gsm8k.jsonl
python scripts/eval_react.py --model <merged_hf_dir> --max-turns 4 \
  --dataset math  --out results/day34/tool_w01_math.jsonl
```

---

## 8. 顺手修掉的两处口径问题

### 8.1 【已修】启动脚本不透传 `TOOL_REWARD_WEIGHT`

`scripts/colab/train_colab.sh` 和 `scripts/cloud/train_tool.sh` 原来只透传自己那份 env 白名单，`TOOL_REWARD_WEIGHT` 不在里面——照原样跑 `w_tool=0.1` 会被**静默降回 0.0**，白烧 23 小时。
已补：两个脚本都新增 `TOOL_REWARD_WEIGHT` 透传与启动回显，并加单测 `test_train_colab_forwards_tool_reward_weight_to_train_script`（`tests/test_colab_scripts.py`）钉住。

### 8.2 评测单轮上限 1024 < 训练 3072

- 训练端：`MAX_RESPONSE=3072`（`configs/grpo_tool_qwen3_1_7b.sh`，Day 31 §7 已从 2048 改上来）。
- 评测端：`src/agentic_rl/config.py` 的 `MAX_RESPONSE_TOKENS = 1024`，是**单轮**生成上限。

结果：MATH 有 35/500（7%）单轮被截断直接判错，GSM8K 3 条。这是「训练/评测口径不一致」，审稿人会问。
建议：额外跑一组 `--max-tokens 2048` 的评测复核（只有评测开销，不用重训），若 acc 上涨就统一口径重测 step140 全量。

---

## 9. 本文数字的复现方式

```bash
source .venv/bin/activate
# §1 四分类
python - <<'PY'
import json, collections
def load(p): return [json.loads(l) for l in open(p)]
num=lambda x: int(float(x or 0))
for ds in ['gsm8k','math']:
    for step,tag in [(40,'global_step_40'),(100,'global_step_100'),(120,'global_step_120'),(140,'global_step_140')]:
        rows=load(f'results/colab/results/tool_{ds}_{tag}.jsonl'); c=collections.Counter()
        for r in rows:
            if r['correct']: c['correct']+=1; continue
            tc=num(r.get('num_tool_calls'))
            if r.get('finish_reason')=='length': c['trunc']+=1
            elif r.get('error')=='max_turns': c['max_turns']+=1
            elif tc==0: c['no_tool']+=1
            else: c['tool_wrong']+=1
        print(ds, step, len(rows), dict(c))
PY
```

§2 交叉表用 `results/day25_kl01/final_{gsm8k,math}.jsonl`（纯推理 GRPO 500 步，83.2%/62.6%）按 `id` 对齐 step140 工具评测明细。

---

## 10. 上机 checklist（按门禁顺序，S1 → S2 → S3）

### S1 干预评测（1–2 h，只花评测机时）

```bash
# 禁止调工具：1 轮 = 模型没机会发起工具调用。同一份 step140 权重、同一全量测试集。
MAX_TURNS=1 bash scripts/colab/eval_colab.sh tool gsm8k global_step_140
MAX_TURNS=1 bash scripts/colab/eval_colab.sh tool math  global_step_140

# 对照就是已有的 4 轮结果，不要重跑：
#   results/colab/results/tool_gsm8k_global_step_140.jsonl  67.2%
#   results/colab/results/tool_math_global_step_140.jsonl   52.4%
```

输出名会自动带 `_turns1` 后缀（2026-11-20 修：原来 tool 模式的输出名只有
`dataset + checkpoint`，换个 `MAX_TURNS` 重跑会直接覆盖 Day 33 的证据文件）。

**判读**：GSM8K 的 `_turns1` 若 ≥ 67.2%，工具在 GSM8K 上是净负；MATH 的 `_turns1` 若显著低于 52.4%，工具在 MATH 上是净正。两边同向就说明"工具价值依赖题型"成立。

顺带把评测口径对齐（单轮 1024 → 2048，见 §8.2）：

```bash
MAX_TOKENS=2048 bash scripts/colab/eval_colab.sh tool math global_step_140
# 输出 tool_math_global_step_140_tok2048
```

### S2 二阶段 RL（L4 ~10 h / 60 步）——前置三项，缺一不开卡

1. **格式合规率 + 全 0 组占比**：先跑 5 步冒烟，dump rollout 里能 parse 出 `tool_call` 的比例。合规率太低 → 整组 reward 恒 0 → 梯度为 0，步数白烧。
2. **确认装着的 verl 有没有 `filter_groups`**（本地只有源码转储，`.venv` 里没装 verl，无法先验）：
   ```bash
   python -c "import verl.trainer.config as c; print([k for k in dir(c) if 'Filter' in k])"
   ```
3. **打开动态采样**（键名以第 2 步的输出为准）：
   ```bash
   algorithm.filter_groups.enable=true algorithm.filter_groups.metric=reward
   ```
   `max_num_gen_batches=0` 的语义本地无法确认，开跑前读一次该字段的注释。

```bash
# 初值换成纯推理 GRPO 的 500 步合并权重（MODEL 指向合并后的 HF 目录）
RUN=grpo_tool_from_reasoning STEPS=60 TRAIN_BS=32 SAVE_FREQ=20 TOOL_REWARD_WEIGHT=0.0 \
MODEL=/content/models/Qwen3-1.7B-grpo-kl01-500step \
  bash /content/agentic_rl/scripts/colab/train_colab.sh
```

**门禁**：`_turns1` 之外的正式全量评测若能从 67.2% 补到 ≥ 75%，说明病根主要是初值被 base 拖累，S3 可以降级为"锦上添花"；补不上再做 S3。

### S3 冷启动 SFT（只在 S2 补不上差距时做）

```bash
# 1) 用强模型 greedy 采正确轨迹（别用 T=0.9：Day 27 的老师比 greedy 弱，只涨 +1.1）
python scripts/build_sft_data.py --data data/processed/gsm8k_train.parquet \
  --model <strong_ckpt> --n 1 --temperature 0.0 --max-per-problem 1 \
  --out /root/results/strong_cot_gsm8k.jsonl

# 2) 合成 ReAct 轨迹（真实沙箱执行，答案仍判对才保留）
python scripts/synth_tool_traces.py --in /root/results/strong_cot_gsm8k.jsonl \
  --out /root/data/processed/sft_tool_coldstart.jsonl --max-calls 2 --direct-ratio 0.3

# 3) 转 verl SFT trainer 要的 parquet
python scripts/build_sft_parquet.py --inputs /root/data/processed/sft_tool_coldstart.jsonl \
  --out /root/data/processed/sft_tool_train.parquet

# 4) SFT（先 LoRA r=32 两 epoch，和 Day 27 同口径）
TRAIN=/root/data/processed/sft_tool_train.parquet OUT=/root/checkpoints/sft_tool_coldstart \
  bash configs/sft_lora_qwen3_1_7b.sh
```

**S3 的三个已知风险**

1. **系统提示可能不逐字一致**：合成数据用 `REACT_TOOL_SYSTEM_PROMPT`，但 RL 时工具 schema 由 chat template 的 `tools=` 注入。SFT 前后各打印一次渲染结果对比，不一致就先对齐再训。
2. **LoRA 可能学不会格式迁移**：Day 27 的 LoRA（r=32、2 epoch）只涨 +1.1。SFT 后先验"能否稳定输出 `tool_calls`"，不行就升全参 SFT。
3. **负样本比例会改变行为分布**：60.5% 是有可外包算式的题，其余自然落入 negative 池。若实测"不调工具"比例过高（选择性过强），把 `--direct-ratio` 从 0.3 降到 0.2。

### 10.1 实测纠正（2026-11-20）：`MAX_TURNS=1` 不是「禁止调工具」

S1 第一版按「跑 `MAX_TURNS=1` 就等于把工具拿掉」设计，**实测证伪**：

```
react agent (gsm8k): n=1319 acc=19.1% tool_calls=0.74 turns=1.00 errors=980
```

模型照样在 74% 的题上发起工具调用，只是只有 1 轮，observation 永远回不来——它对着黑洞写完答案。
19.1% 量到的是「被截断的 ReAct」，不是「无工具 CoT」。拿它比 67.2% 会得出「工具值 +48 点」的荒谬结论。

**正确的自变量是换 prompt，不是砍轮数**：同一份合并权重用纯 CoT prompt 跑（`eval_zeroshot.py`）。
`eval_colab.sh` 已新增 `zeroshot_ckpt` 模式（输出 `cot_notool_<dataset>_<ckpt>`），
`run_s1.sh` 已改成三条：GSM8K 纯 CoT / MATH 纯 CoT / MATH 带工具单轮 2048，并**拒绝** `MAX_TURNS=1`。

判读逻辑没变，只是对照组换了：
- GSM8K 纯 CoT vs 带工具 67.2%
- MATH 纯 CoT vs 带工具 52.4%
- MATH 单轮 2048 vs 单轮 1024 的 52.4%

教训记在这里：判读标准写成「工具拿掉会怎样」时，要确认拿掉的是**工具**，不是**工具回来的路**。

---

## 11. S1 干预评测结果（2026-11-20 实测，Colab L4，共花 1.40 CU）

同一份 `global_step_140` 合并权重，三组对照。数据落在 `results/day36_s1/`。

### 11.1 主表

| 组 | GSM8K (1319) | MATH-500 (500) | 说明 |
|---|---|---|---|
| 带工具 · 4 轮（Day 33 主实验） | 67.2% | 52.4% | 截断 G/M = 3 / 36 |
| **纯 CoT · 无工具**（同权重） | **78.2%** | 57.6% @1024 → **66.2% @2048** | 无工具 = 换 prompt，不是砍轮数（§10.1） |
| base Qwen3-1.7B 纯 CoT | 78.2% @1024 | 58.2% @1024 → **64.2% @2048** | 参考文献线 |

**因果结论（同一权重、只换 prompt）**：

- GSM8K：无工具 78.2% vs 带工具 67.2% → **工具净亏 11.0 点**，逐题看净损 **145 题**（230 题只有无工具能做对，85 题反之）。
- MATH：无工具 66.2%（@2048）vs 带工具 52.4% → **工具净亏 13.8 点**，净损 **69 题**（99 vs 30）。

这**推翻了 #2 里基于观测数据的判断**（当时用题内 DiD 说"MATH 上工具是正资产 +7~9 点"）。观测数据压不住选择偏差，干预一上就反了。教训：题内 DiD 只能当线索，不能当结论。

### 11.2 顺带发现的测量口径问题（比消融本身更重要）

**MATH 全线被 1024 单轮上限低估**：

| 权重 | @1024 | @2048 | 差 |
|---|---|---|---|
| base | 58.2% | 64.2% | +6.0 |
| tool-RL step140（无工具） | 57.6% | 66.2% | +8.6 |

截断数：108 → 54（tool-RL），48（base）。GSM8K 不受影响（78.2%，截断 1）——它的解本来就短。

**后果**：项目里所有 MATH 数字（baseline 0 的 58.2、纯推理 GRPO 的 62.6、SFT 的 59.0、带工具 52.4）都要按 2048 重测，否则四组对比的口径是错的。

### 11.3 另一个反直觉结果：带工具没吃到 2048 的便宜

MATH 带工具 1024 → 52.4%，2048 → **52.0%（−0.4，持平）**。
原因：多轮模式下推理被切成每轮 <1024，撞上限的是"整条轨迹"而不是"单轮"，所以放宽单轮预算对它没用。而纯 CoT 是一整段长解，放宽直接多赚 8.6 点。

### 11.4 能力到底有没有被 RL 改变

同口径（2048）比：tool-RL 权重纯 CoT **66.2%** > base **64.2%** → **+2.0 点**。
也就是说 140 步工具 RL 对**底层数学能力**只带来 +2.0，而它在工具框架内从 46.0 拉到 67.2（+21.2）——**大部分进步是把被格式压掉的部分捞回来，不是学会了新东西。**

### 11.5 下一步候选（按性价比排）

1. **S1.5 Prompt 消融（~0.5 CU，不训练）**：同一权重、同一工具接口，只改 system prompt——加一句"先写出完整列式与条件清单，再决定是否调用工具"。若能把 67.2 拉起来几点，就直接定位到"格式压缩了建模"，这比训 10 小时的 S2 便宜 20 倍。
2. **MATH 全组按 2048 重测（~0.5 CU/组）**：修正 §11.2 的口径问题，否则主表不可比。
3. **S2 二阶段 RL（~10 h）**：从纯推理 ckpt 出发做工具 RL 60 步。
4. **S3 冷启动 SFT**：只有当 S1.5/S2 都补不上这 11–14 点时才做。

---

## 12. S1.5 prompt 消融结果（2026-11-20，成本 1.22 CU）

只改 system prompt，权重、数据、工具接口、轮数上限全部不动。变体定义在
`src/agentic_rl/prompts.py:TOOL_PROMPT_VARIANTS`，通过 `--prompt-variant` / `PROMPT_VARIANT` 切换。

### 12.1 主表（数据在 `results/day35_s15/`）

| 变体 | GSM8K | Δ | MATH-500 | Δ | GSM8K 调用均值 |
|---|---|---|---|---|---|
| `default`（主实验口径） | 67.2% | — | 52.4% | — | 0.78 |
| `plan_first`（先写已知/所求/算式顺序，再决定调不调） | **71.5%** | **+4.3** | 52.8% | +0.4 | 0.95 |
| `selective`（再加「一两步小算术不值得调工具」） | **72.6%** | **+5.4** | 52.2% | −0.2 | 0.72 |

逐题看（对比 default）：GSM8K 上 `selective` 新增做对 194 题、新做坏 122 题，**净 +72 题**；
MATH 上 `plan_first` 净 +2 题、`selective` 净 −1 题——完全没动。

### 12.2 两条结论

1. **GSM8K 的病根确认是「不先建模就抢跑写代码」**：一段 prompt 就把 11.0 点的差距收回 5.4 点，
   且 `selective` 把调用次数从 0.78 降到 0.72、`errors` 从 9 降到 5。
   注意 `plan_first` 调用次数反而升到 0.95 还涨分——说明**「调得多」本身不是病灶，「不先想」才是**。
2. **MATH 的病根不是这个**：三个变体在 MATH 上纹丝不动（52.4 / 52.8 / 52.2）。
   而 MATH 的差距是 13.8 点（无工具 66.2%）。MATH 错题里截断占 39 条（7.8%）、轮数打满 19 条，
   剩下的主体是「读题/建模错 + 长推理被切碎」。这条要去 S2/S3 改权重或改多轮结构，
   光调 prompt 没用——S1.5 的价值就在于**把 MATH 从「格式问题」这个假设里排除掉了**。

### 12.3 途中修的崩溃 bug（重要）

`selective/MATH` 第一次跑在 462/500 处整个评测崩掉：

```
vllm.exceptions.VLLMValidationError: This model's maximum context length is 4096 tokens.
However, you requested 0 output tokens and your prompt contains at least 4097 input tokens.
```

根因：`eval_react.py` 的 `--max-model-len` 默认 4096，而多轮工具调用的 observation 会累积，
单条轨迹一超 4096 就抛异常，**一条坏样本打死整份评测**（训练端用的是 4352）。
已修：默认抬到 8192，并开放 `MAX_MODEL_LEN` 环境变量透传。

**遗留风险**：评测层没有对「超长轨迹」做容错——一条超长 prompt 就能让 500 条白跑 462 条。
下次再动评测脚本时，值得把单条轨迹的失败隔离成 `error="context_overflow"` 而不是抛到顶层。

### 12.4 下一步（更新版）

1. **MATH 全组按 2048 重测**（§11.2 的口径问题）——仍然必须做，否则主表不可比。
2. **S3 冷启动 SFT 的配方现在更清楚了**：要教的是「先写列式再调工具」+「小算术不调」，
   而不是泛泛的「会用工具」。但 S1.5 已证明 prompt 就能拿到 +5.4，
   所以 **S3 的增量必须 ≥ 5.4 点才值得做**——这个门槛要写进门禁。
3. **MATH 单独攻**：既然 prompt 无效，优先查「多轮把长推理切碎」这条（比如允许单轮更长、
   或让模型在助手轮里一次性写完解题链，只在数值计算处插工具）。

---

## 13. 配对拆解：掉分是「提示词改了推理形态」，不是「工具执行」（2026-11-20）

S1.5 之后又做了一次**同题配对**：不是比总体 acc，而是把工具模式的结果按「这道题到底调了几次工具」
切开，再看**同一批题**在纯 CoT 下的正确率（`results/day36_s1/cot_notool_*@2048`）。

| 子集 | GSM8K 工具模式 | GSM8K 纯 CoT | Δ | MATH 工具模式 | MATH 纯 CoT | Δ |
|---|---|---|---|---|---|---|
| 工具模式下**没调工具** | 74.2% (n=337) | 78.9% | **−4.7** | 42.3% (n=168) | 51.8% | **−9.5** |
| 调了 1 次 | 65.8% (n=962) | 78.0% | −12.2 | 62.2% (n=275) | 76.4% | −14.2 |
| 调了 2+ 次 | 15.0% (n=20) | 75.0% | −60.0 | 35.1% (n=57) | 59.6% | −24.6 |

**关键那一行是第一行**：模型一次工具都没调、纯靠自己在同一批题上作答，只要 system prompt 是
ReAct 工具版，就比纯 CoT 低 GSM8K **4.7 点** / MATH **9.5 点**。

（注意跨子集不可比：MATH「调 1 次」子集本身更容易——纯 CoT 在该子集有 76.4%，
而「没调工具」子集只有 51.8%。所以只能做**子集内**的工具 vs 纯CoT 对比，不能拿 42.3 比 62.2。）

### 13.1 由此得到的两层损耗

1. **格式税（prompt tax）**：换成 ReAct 提示词，即使不调工具也掉 4.7 / 9.5 点。
2. **调用税（call tax）**：真的调工具再额外掉 7.5 / 4.7 点（4.7+7.5≈12.2，9.5+4.7≈14.2）。

这解释了 S1.5 的怪现象：`plan_first`/`selective` 只能动「调用策略」，动不了「推理形态」，
所以 GSM8K 拿到 +5.4（那里的主要损失是调用策略），MATH 一动不动（那里的主要损失是格式税）。

### 13.2 「MATH 全组 2048 重测」实际做不成

纯推理 GRPO（500 步）与 LoRA SFT 的合并权重**没有归档**（那是 Day 24–27 的 Colab 临时盘，
`merge → Drive` 的流程 Day 31 才有）。本地 `checkpoints/` 只有 MiniMind 和 tokenizer。
所以那两行的 MATH 数字只能保留 1024 口径，**必须在论文/简历里标注口径不一致**：

- 1024 口径内部可比（base 58.2 / 纯推理 RL 62.6 / SFT 59.0 / 带工具 52.4）
- 2048 口径只有 base 64.2 与 tool-RL 66.2 / 52.0 三行

重跑纯推理 GRPO 500 步 ≈ 14 h，SFT ≈ 45 min + 自采样，成本明显高于收益——记作已知限制。

### 13.3 S1.6（下一组实验）：把推理拉回长 CoT 形态

新增变体 `cot_first`：一整段连续解、最多两次工具调用、拿到数就接着写、禁止重新规划。
单轮 2048 + 上下文 8192。预期：MATH 若从 52.4 明显往上走，说明格式税是主因，
剩下的天花板差距留给 S3；若仍不动，格式假设就彻底排除，只能改权重。

脚本：`scripts/colab/run_s16.sh`。判读表：`/content/results/s16_verdict.txt`。

---

## 14. S1.6 结果：GSM8K 的格式税被完全消掉，MATH 还剩 7 点结构性损耗（2026-11-20，成本 0.89 CU）

变体 `cot_first`：一整段连续解 + 最多两次工具调用 + 拿到数接着写、禁止重新规划。单轮 2048、上下文 8192。

### 14.1 主表

| 组 | GSM8K | Δ vs default | MATH-500 | Δ vs default |
|---|---|---|---|---|
| `default`（ReAct，主实验口径） | 67.2% | — | 52.4% | — |
| **`cot_first`** | **77.5%** | **+10.3** | **56.6%** | +4.2 |
| 纯 CoT 天花板（无工具 schema） | 78.2% | +11.0 | 66.2% | +13.8 |
| `cot_first` @4096 单轮（仅 MATH） | — | — | 55.2% | +2.8 |

调用统计：GSM8K `tool_calls=0.40 turns=1.40 errors=0`（default 是 0.78 / 1.77 / 9）。
**一行 prompt 把 11.0 点的缺口收回 10.3 点，剩 0.7 点。**

### 14.2 同题配对：GSM8K 的税已经归零，MATH 还留着 7 点

| 数据集 / 子集 | n | cot_first | 纯 CoT（同题） | Δ |
|---|---|---|---|---|
| GSM8K 没调工具 | 789 (59.8%) | 76.4% | 78.1% | **−1.6** |
| GSM8K 调了 1 次 | 527 (40.0%) | 78.9% | 78.6% | **+0.4** |
| MATH 没调工具 | 344 (68.8%) | 56.7% | 63.7% | **−7.0** |
| MATH 调了 1 次 | 145 (29.0%) | 60.7% | 73.1% | −12.4 |
| MATH 调了 2+ 次 | 11 (2.2%) | 0.0% | 54.5% | −54.5 |

两条结论：

1. **GSM8K 上工具已经不亏了**：调 1 次的子集甚至 +0.4 点。也就是说「工具本身没用」是错的——
   S1 看到的 −11.0 点全部来自**提示词形态**，`cot_first` 把它消掉了。这是可以直接写进简历的一行：
   *"通过把推理从 plan→execute 两段式改回连续长 CoT 形态，单条 prompt 把 ReAct 相对纯 CoT 的
   11.0 点损耗压到 0.7 点，同时把工具调用从 0.78 降到 0.40。"*
2. **MATH 还剩 7 点结构性损耗**：即使 `cot_first`、即使**一次工具都没调**，同题仍比纯 CoT 低 7.0 点。
   而把单轮上限从 2048 提到 4096 反而降到 55.2%（截断 36→29）——**所以这不是长度问题**。
   剩下的差异只剩一个变量：**system prompt 里存在工具 schema 这件事本身**。

### 14.3 对后续路线的判决

- **S3 冷启动 SFT 的门槛要重定**：GSM8K 已被一行 prompt 解决，SFT 在 GSM8K 上没多少空间；
  它的唯一价值是攻 MATH 那 7 点结构性损耗。所以 **S3 的验收标准改成「MATH 相对 cot_first@2048
  提升 ≥ 3 点」**（7 点里拿到一半就算成功），否则 23 小时不如不用工具。
- **最省的产品级结论**：MATH 类题目直接走纯 CoT（66.2%），GSM8K 类题目走 `cot_first`（77.5%）。
  这本身就是「按题型自适应」的一个干净实现，不需要训练。
- 若要验证「工具 schema 在场」是不是真凶，还剩一个便宜实验：同一 prompt 但**不传 `tools=`**，
  此时模型收到的是同一段文字、没有工具定义 → 若 MATH 回升到 63%+，就坐实是 schema 而非文字。

---

## 15. S1.7 schema 隔离：确认「工具 schema 在场」就是主犯（2026-11-20，成本 0.51 CU）

同一段 `cot_first` 文字，**不往 chat template 传 `tools=`**（系统提示词、解析器、执行链路全不变，
所以模型仍可凭 `<tool_call>` 文本标签调用）。唯一变量：schema 有没有注入。

| 数据集 | cot_first（有 schema） | cot_first（**无 schema**） | Δ | 纯 CoT 天花板 |
|---|---|---|---|---|
| GSM8K | 77.5%（调用 0.40） | **78.9%（调用 0.01）** | +1.4 | 78.2 |
| MATH-500 | 56.6%（调用 0.36） | **61.8%（调用 0.03）** | **+5.2** | 66.2 |

### 15.1 完整的阶梯（全部同一份 global_step_140 权重）

| 设置 | GSM8K | MATH-500 | 调用率 |
|---|---|---|---|
| 默认 ReAct + schema（主实验） | 67.2% | 52.4% | 0.78 / 0.88 |
| `cot_first` + schema | 77.5% | 56.6% | 0.40 / 0.36 |
| `cot_first` **无 schema** | **78.9%** | **61.8%** | 0.01 / 0.03 |
| 纯 CoT（COT_SYSTEM_PROMPT，无 schema） | 78.2% | 66.2% | 0 |

三件事被钉死：

1. **GSM8K 已经到天花板**：无 schema 的 78.9% 与纯 CoT 78.2% 在噪声内，工具那条线没有额外空间了。
2. **MATH 的 7 点损耗里，5.2 点来自 schema**：去掉 schema 后调用率从 0.36 掉到 0.03——
   模型自己就不想用了，行为回到长 CoT，分数跟着回来。这坐实了「schema 把模型推进另一种分布」。
3. **还剩 4.4 点是提示词文字本身**：同一段 `cot_first` 文字里仍在描述"你有工具、可以调用"，
   和干净的 `COT_SYSTEM_PROMPT` 不同。要在 1.7B 上追平，只能靠训练（S3）或干脆不挂工具。

### 15.2 对项目主结论的影响（必须如实写）

- 「带工具 RL 打败 prompt Agent」仍然成立：67.2% vs 46.0%（+21.2）。
- 但「带工具打败不用工具」**不成立**：主实验 67.2 / 52.4 都低于同权重纯 CoT 78.2 / 66.2。
- 也就是说 140 步工具 RL **修好了自己制造的坑，但没有跑赢不用工具的基线**。
  这是项目里最有价值的一句诚实结论，也是 S3 唯一还值得做的理由。

### 15.3 S3 的门槛再上调（第三次修正）

原定「MATH 相对 cot_first +3 点」已经过时。现在是：**工具路线必须打赢最好的无工具配置**，
即 MATH ≥ 66.2%、GSM8K ≥ 78.9%。做不到就别上工具——把这条写进 README 的 limitations 反而更可信。

---

## 16. S1.8 补齐 2×2：两个税各自存在、在 MATH 上近似可加（2026-11-20，成本 1.21 CU）

最后一格 = **干净 CoT 提示词（完全没提工具）+ 照常注入 schema**。四个格子全是同一份
`global_step_140` 权重、单轮 2048、上下文 8192。

### 16.1 GSM8K（1319 题）

| | 有 schema | 无 schema |
|---|---|---|
| `cot_first` 文字 | 77.5%（调用 0.40） | 78.9%（0.01） |
| 干净 CoT 文字 | 75.6%（0.10） | 78.2%（0） |

schema 的代价 = 78.2 − 75.6 = **2.6 点**；`cot_first` 文字本身**没有代价**（78.9 ≈ 78.2）。
而且 `cot_first` + schema（77.5）比干净文字 + schema（75.6）还高 1.9 点——
说明在 GSM8K 上，**我们写的那段"先连续解、只在算不动处调工具"的文字，正好把 schema 的负面影响吸收掉了**。

### 16.2 MATH-500（500 题）——干净的加法结构

| | 有 schema | 无 schema | 行差 |
|---|---|---|---|
| `cot_first` 文字 | 56.6% | 61.8% | −5.2 |
| 干净 CoT 文字 | **61.8%** | 66.2% | −4.4 |
| 列差 | −5.2 | −4.4 | — |

- schema 的代价：66.2 → 61.8 = **−4.4**
- 「提到工具」这段文字的代价：66.2 → 61.8 = **−4.4**
- 两者叠加：66.2 − 4.4 − 4.4 ≈ 57.4，实测 56.6（交互项 −0.8）→ **近似可加，没有强协同**

### 16.3 结论（这一组实验的终点）

1. **在 1.7B + 140 步工具 RL 这个设置下，工具接口的净收益为负**：最优工具配置（`cot_first` 77.5 / 56.6）
   仍低于同权重纯 CoT（78.2 / 66.2），MATH 差 9.6 点。
2. **损耗被拆成两个独立的、各约 4.4 点（MATH）的来源**：schema 在场 + 提示词里提到工具。
   这不是"工具不好用"，而是"挂工具的**形式**本身改变了模型的推理分布"。
3. **GSM8K 可以被提示词救回来**（77.5，差天花板 0.7）；**MATH 不行**（差 9.6）。
   分水岭大概是：GSM8K 的推理链短、模型本来就想得清楚；MATH 的长推导一旦被"随时可能调工具"的
   语境打散，就回不来。

### 16.4 这组实验给项目的最终定位

- 主结论保留：**工具 RL 把 prompt Agent 的 46.0% 修到 67.2%（+21.2）**，这是真结果。
- 但必须同时写清：**这个数字仍然低于"什么都不改"的纯 CoT 78.2%**。
- 真正有价值的知识产出是 §16.2 那张 2×2：**工具成本可以被分解、量化、并且分题型**。
  这比"我训了个工具 RL 涨了 21 点"更接近研究工作该有的样子。
- S3（冷启动 SFT）的门槛维持最高：MATH 必须 ≥ 66.2，即要一次性补掉 9.6 点。

---

## 17. S3 冷启动 SFT 成功：单靠 SFT 就超过了所有工具配置（2026-11-20 深夜，G4）

### 17.1 硬件换档

抢到 Colab **G4**（不是 A100，是更好的东西）：`NVIDIA RTX PRO 6000 Blackwell Server Edition`，
**95.6 GB 显存**、48 vCPU / **176 GB 内存**、236 GB 磁盘。训练步时从 L4 的 600 s **降到 156–210 s**。

### 17.2 流水线（`scripts/colab/run_s3.sh`）

| 步骤 | 结果 |
|---|---|
| base greedy 采正确 CoT（GSM8K 3000 题 / MATH 2000 题，T=0、n=1） | 2508 / 1615 条 |
| `synth_tool_traces.py` 合成 ReAct 轨迹（覆盖率约 60%，30% 负样本） | 4020 条进训练 |
| 全参 SFT（2 epoch、lr 5e-5、bs 8×accum 4、max_len 4096） | 251 步、loss 0.33 → 0.036、约 13 分钟 |
| 产出 | `/content/checkpoints/sft_tool_hf`（3.3 GB HF 权重） |

**踩的两个坑**：

1. **verl 0.9.1 的 `sft_trainer` 与装着的 transformers 不兼容**：
   `ImportError: cannot import name 'Qwen2VLCausalLMOutputWithPast'` —— import 就炸。
   为一次格式微调去动 transformers 版本、再冒把已跑通的 RL 链路弄坏的风险不值得，
   于是自己写了 `scripts/sft_tool.py`（约 200 行，AdamW + cosine + 只对 assistant token 算 loss）。
2. **Qwen3 模板不支持 `return_assistant_tokens_mask`**（没有 `{% generation %}`，返回全 0）。
   改用「渲染前缀的字符边界 + fast tokenizer offset mapping」精确切出 assistant 区间：
   实测切出来的段包含 `<tool_call>{...}</tool_call>`、**不含** `<tool_response>`，与 RL 时的
   `response_mask` 口径一致。

### 17.3 结果：SFT 单独就打赢了所有工具配置

| 模型 / 配置 | GSM8K | MATH-500 | 工具调用均值 |
|---|---|---|---|
| prompt Agent（base） | 46.0% | 38.8% | 1.03 / 1.25 |
| 带工具 GRPO 140 步（旧主方法） | 67.2% | 52.4% | 0.78 / 0.88 |
| `cot_first` 提示词（旧最好工具配置） | 77.5% | 56.6% | 0.40 / 0.36 |
| 纯 CoT（无工具天花板） | 78.2% | 66.2% | 0 |
| **冷启动 SFT（本次）** | **78.6%** | 58.6% @1024 → **63.2% @2048** | 0.06 / 0.02 |

三条可写进简历的事实：

1. **SFT 把工具格式的税全部抹平了**：GSM8K 78.6% ≥ 纯 CoT 78.2%，而工具调用只有 0.06 —— 
   模型学会了"大部分题根本不用调工具，直接在连续推理里算"。
2. **相对旧主方法 +11.4 / +10.8 点**（67.2→78.6、52.4→63.2），且这是**同一套工具接口**下的比较。
3. **MATH 离无工具天花板只剩 3.0 点**（63.2 vs 66.2），比旧主方法好了 10.8 点。

### 17.4 正在跑：S3 后半段（SFT → RL 140 步）

- 起点：`MODEL=/content/checkpoints/sft_tool_hf`，同口径（TRAIN_BS=32、n=8、T=0.7、kl 0.01、140 步）
- G4 上 **156–210 s/步**，预计 **6–8 小时**
- 前两步观测：`critic/score/mean` 0.30 → 0.355（旧主方法起手是 0.157）；`num_turns` ≈ 2.0；
  `response_length` 485–703；显存 33/95 GB；G4 上没有内存墙，不需要 offload
- 会话：`g4probe`；日志 `/content/logs/train_grpo_tool_s3.log`；ckpt `/content/checkpoints/grpo_tool_s3`

**明天要做的三件事**：① 训练跑完看曲线与全量评测（门槛：MATH ≥ 66.2 才有资格说"工具路线成立"）；
② 拉结果 + 归档权重到 Drive；③ 把 §17.3 这张表写进 README 的 TL;DR。

---

## 18. S3 完整结果：SFT 是全部功劳，RL 在它上面几乎没加东西（2026-11-22 实测）

链路：base greedy 采 2508+1615 条正确 CoT → 合成 4043 条 ReAct 轨迹 → 全参 SFT（253 步）
→ 从 SFT 权重跑工具 RL 140 步（同口径：TRAIN_BS=32、n=8、T=0.7、kl 0.01）。

### 18.1 最终阶梯（同一套工具接口与评测协议）

| 阶段 | GSM8K | MATH-500 | 工具调用均值 |
|---|---|---|---|
| prompt Agent（base） | 46.0% | 38.8% | 1.03 / 1.25 |
| 旧主方法：从 base 直接工具 RL 140 步 | 67.2% | 52.4%（1024 口径） | 0.78 / 0.88 |
| 纯 CoT 天花板（无工具） | 78.2% | 66.2%（2048 口径） | 0 |
| 冷启动 SFT（253 步） | 78.6% | 63.2% | 0.06 / 0.02 |
| **SFT + RL 140 步** | **78.2%** | **64.8%** | 0.08 / 0.03 |

**RL 相对 SFT 的增量：GSM8K −0.4 点、MATH +1.6 点。** 前者在噪声内，后者刚过 1 点阈值。

### 18.2 训练曲线（`results/day37_s3rl/train.log`，140 步全解析）

| 区间 | reward | 熵 | 回答长度 | 步时 |
|---|---|---|---|---|
| 前 20 步 | 0.350 | 0.044 | 555 | 172 s |
| 中段 60–80 | 0.312 | 0.044 | 589 | 180 s |
| 后 20 步 | 0.324 | 0.043 | 568 | 176 s |

**曲线是平的**，熵从头到尾 0.044——SFT 已经把分布收得很窄，RL 没有可探索的空间。
这和评测端的 −0.4 / +1.6 完全对得上：不是评测噪声，是训练真的没学到东西。

### 18.3 判决（对着预注册门槛）

门槛是「工具路线必须打赢最好的无工具配置」= MATH ≥ 66.2。**实测 64.8，差 1.4 点，未达标。**

诚实的结论：

1. **真正有用的是冷启动 SFT**：把 46.0 → 78.6 / 38.8 → 63.2，一次 13 分钟的训练，
   比 140 步 RL（6.9 小时）贡献大一个量级。
2. **在 SFT 之上再加 RL 几乎无效**（−0.4 / +1.6），原因写在曲线上：熵已 0.044，
   训练 reward 140 步零增长。
3. **工具仍然打不赢不用工具**（78.2 / 64.8 vs 78.2 / 66.2）。所以这个项目最诚实的定位是：
   *「工具 RL 修好了自己造成的 21 点损失，但没跑赢不用工具的基线；真正有效的是把推理形态
   通过数据教回来（cold-start SFT）。」*

### 18.4 工程教训（这轮又踩了三个）

1. **verl 的 FSDP 合并器三处路径陷阱**（`scripts/colab/merge_eval_s3.sh` 都写了注释）：
   - ckpt 根目录没有 `config.json` → 合并器会去 HF hub 找，报 `validate_repo_id`
   - 它读的是 `<local_dir>/huggingface/config.json`，而 verl 只写了 `tokenizer_config.json`
   - `--local_dir` 必须指到 **`actor/`**（`fsdp_config.json` + `model_world_size_*.pt` + `huggingface/` 三样只在那里齐备）
2. **keepalive 看到 done 哨兵会主动退出**（设计如此），但**没人停卡** → VM 空转到被回收，
   白烧十几 CU。收尾脚本必须自带 `colab stop`。
3. 这一轮的 Drive 守卫与逐步备份全部生效：采样/合成/SFT/RL 权重都在 Drive 上，会话回收后零损失。

---

## 19. 补上最后一格：base + `cot_first`（2026-11-22 深夜，G4，1.65 CU）

之前缺「base 权重 + 连续解提示词」这一格，导致「+10.3 点里有多少是提示词、多少是那 140 步 RL」分不开。补测结果：

| 配置（全部同一套工具接口与判分器） | GSM8K | MATH-500 |
|---|---|---|
| base + 原始 ReAct 提示词 | 46.0% | 38.8% |
| **base + `cot_first`** | **74.9%**（调用 0.46，报错 0） | **52.2%**（调用 0.51，截断 40） |
| step140 + `cot_first` | 77.5% | 56.6% |
| base + 纯 CoT（无工具 schema） | 78.2% | 64.2% |

### 19.1 分解结果

| 数据集 | 提示词贡献 | RL（140 步）贡献 | 仍差纯 CoT |
|---|---|---|---|
| GSM8K | 46.0 → 74.9 = **+28.9** | 74.9 → 77.5 = **+2.6** | −0.7 |
| MATH | 38.8 → 52.2 = **+13.4** | 52.2 → 56.6 = **+4.4** | −7.6（对比 64.2） |

三条修正过的判断：

1. **GSM8K 上提示词解释掉了 29 点里的 28.9 点**，RL 只剩 +2.6。之前说「cot_first +10.3」是相对「step140 + 原始提示词」的，那个对比把 RL 学到的一部分算进了提示词收益里——现在拆干净了。
2. **MATH 是唯一 RL 真正有额外贡献的地方**（+4.4）：base 在工具语境下只有 52.2，即便换成连续解也拉不动，说明 MATH 上工具 RL 确实学到了一点东西（把工具用在数值步骤上），只是总量仍低于「不用工具」。
3. **两个数据集上「提示词」都是主要杠杆**（+28.9 / +13.4），二者都比 RL 大 6–11 倍。

### 19.2 一个反直觉细节

MATH 上 base + `cot_first`（52.2，2048 单轮）**低于** base + 纯 CoT（1024 单轮时就 58.2）。
也就是说：**同样的权重，只要 prompt 里带着工具，即使一次都不打算调，MATH 也会掉**——这与 §16 的「schema 税 + 文字税」互相印证，且在 base 权重上更明显（没有 RL 补偿）。

### 19.3 至此证据链闭合

- 工具接口的代价：GSM8K −32.2 / MATH −25.4（base 上，ReAct vs 纯 CoT）
- 代价的组成：schema −4.4 + 文字 −4.4~5.2（MATH，近似可加）
- 代价能被什么抵消：**提示词（+28.9 / +13.4）≫ RL（+2.6 / +4.4）≫ SFT 冷启动（+32.6 / +24.4）**
- 最终交付：分题型策略 —— GSM8K 用连续解 + 按需调用（77.5，距天花板 0.7），MATH 直接不用工具（64.2）

---

## 20. E1 题集与脚本就绪：把「必须用工具」变成可测的实验（2026-11-22 夜）

### 20.1 为什么现有题集回答不了这个问题

GSM8K / MATH 都是**推理题**，算术只是中间步骤。Day 34 §1 的失败模式分析已经说明：
78% 的错题是「式子建错」而不是「算错」——所以工具的价值被读题能力淹没了，
测出来的永远是「模型会不会用工具」，而不是「工具有没有用」。

E1 反过来：**推理难度压到最低（直接给算式），算术难度拉到模型必然出错**。

### 20.2 题集设计（`scripts/build_musttool_set.py` → `data/datasets/musttool.jsonl`）

200 题，六个家族（id 前缀即家族名，便于按家族拆判读）：

| 家族 | 内容 | 题量 | 难度依据 |
|---|---|---|---|
| `big_mul` | 两个四位数相乘 | 30 | 答案 8 位 |
| `big_div` | 七位数 ÷ 两位数 | 30 | 答案 5 位（**初版写错**：六位÷三位时答案只有 3 位，测试抓出来后改掉） |
| `long_sum` | 三十个四位数连加 | 30 | 答案 8 位 |
| `mod_pow` | a^b mod m（b 取 7–13） | 30 | 要先把 a^b 算出来 |
| `iterate` | x_{k+1}=a·x_k+b 递推 12 次 | 30 | 累积误差 |
| `easy` | 两个一位/两位数相乘 | 50 | **控制组**：两配置都该接近 100% |

判分沿用 `dataset="gsm8k"` 的数值判分（answer 写成 `#### N`），所以和主实验同一套判据。
生成是确定性的（每家族独立随机流 + 固定 seed），同 seed 永远同一份题集。

单测（`tests/test_musttool_set.py`，6 条）覆盖：确定性、**每条 gold 用另一条路径独立复算**、
难题答案位数下限、控制组难度上限、能被 `load_problems` 直接读、id 前缀与家族一致。

### 20.3 三个配置与判读

`scripts/colab/run_enhance.sh`（E1 部分）：

- **A** base + 纯 CoT（`zeroshot`，无工具）—— 天花板
- **B** base + `cot_first`（`react`，有工具、未训练）
- **C** step140 + `cot_first`（`tool`，旧主方法权重；**需要 Drive 或本地权重**，没有就自动跳过并说明原因）

判读：难题五列若 **C > A**，说明工具在必须用时确有价值，项目叙事改成「工具该用在哪」；
若 **C ≤ A**，「1.7B 上工具无价值」就被钉死。`easy` 列是控制组，三行都该接近 100%。

### 20.4 现状

本地全部就绪，**未上机**。E1 只需评测：约 200 题 × 3 配置 ≈ **0.3–0.6 CU**。
上机前置：把 `musttool.jsonl` 打进 bundle（`make_bundle.sh` 已经含 `data/datasets`），
若 `data/datasets` 不在打包白名单里需要补一行。

---

## 21. E1 完整三配置：工具有用，但「会用工具」的 RL 反而把工具关掉了（2026-11-24 凌晨）

数据：自建 `musttool.jsonl`（200 题 / 6 家族，脚本 `scripts/build_musttool_set.py`）。

### 21.1 总表

| 配置 | 总体 acc | 工具调用均值 | 硬件/精度 |
|---|---|---|---|
| A base + 纯 CoT（无工具） | **58.5%** | 0.00 | T4 / fp16 |
| B base + `cot_first`（有工具，未训练） | **79.5%** | 0.78 | T4 / fp16 |
| C step140 + `cot_first`（有工具，旧主方法权重） | **55.5%** | **0.01** | A100 / bf16 |

**跨硬件不可直接相减**（A/B 在 T4/fp16，C 在 A100/bf16）。但**方向性结论很强**：C 调用率只有 0.01——不是精度问题，是**它根本不调工具了**。

### 21.2 C 按家族拆（A100/bf16，200 题）

| 家族 | acc | 调用均值 |
|---|---|---|
| big_mul | 70.0% | 0.00 |
| big_div | 36.7% | 0.00 |
| long_sum | 50.0% | 0.00 |
| mod_pow | 16.7% | 0.03（仅 1 次调用，且答错） |
| iterate | 33.3% | 0.00 |
| **easy（控制组）** | **98.0%** | 0.00 |

**控制组 98%** → 模型本身没坏，也不是精度造成的；**难题全部不调工具** → 分数全是心算出来的。

### 21.3 这组数据把整条故事改写了

| 数据集 | 工具净效果（同权重对比） |
|---|---|
| GSM8K / MATH（推理为主） | **净负**（−11 / −13.8） |
| 必用工具集（算术密集） | **净正（+21）**，但只在 base 上；**RL 过的模型反而退回 −24 点** |

也就是说：

1. **工具有用，但只在该用的地方**：base 在必须算的题上不用工具只有 58.5%，挂上工具能到 79.5%。
   这推翻了「工具在 1.7B 上完全无价值」这个假设——它的价值**取决于任务类型**。
2. **RL 学到的不是「会用工具」，而是「不用工具」**：140 步工具 RL 把调用率从 base 的 0.78 压到 0.01。
   在 GSM8K 上这是好事（少被工具拖累），但在算术密集任务上就成了坏事——**它把唯一的正收益来源也关掉了**。
3. **控制组证明这不是模型坏了**：C 在 easy 上 98%，A/B 在 easy 上都接近满分。差别只在「难题上要不要调工具」这个决策。

### 21.4 最终可交付的结论（比之前所有版本都更准）

> 工具在**算术密集**任务上净正（base +21），在**推理密集**任务上净负（−11~−13.8）。
> 工具 RL 学到的主要是「少调工具」：这修好了推理任务上的接口税，但也让它在该用工具时不再调用——
> **这是「选择性调用」被过度优化的代价**。真正有效的杠杆是**冷启动 SFT**（把推理形态教回来），
> 而不是更强的 RL。
