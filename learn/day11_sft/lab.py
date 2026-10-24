"""Day 11：拿实验验证读 SFT 代码时得出的结论。

对照的代码：
- third_party/minimind/dataset/lm_dataset.py 第 9–38 行（pre/post_processing_chat）、61–122 行（SFTDataset）
- third_party/minimind/model/tokenizer_config.json 里的 chat_template
- third_party/minimind/trainer/train_full_sft.py（和 train_pretrain.py 几乎一样，只差数据集和超参数）

写完下面 4 个函数（把 raise NotImplementedError 换成你的实现），然后运行：
    .venv/bin/python learn/day11_sft/lab.py

全部在 CPU 上跑。用到的东西都已经准备好了（都不进仓库）：
- data/sft_sample2k.jsonl：SFT 数据的前 2000 行
- checkpoints/minimind/pretrain_768.pth：Day 10 预训练出来的权重
- checkpoints/minimind/full_sft_768.pth：今天 SFT 跑完以后拉回来，练习 4 才会用上它
"""

import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party" / "minimind"))

from transformers import AutoTokenizer, PreTrainedTokenizerBase  # noqa: E402

from dataset.lm_dataset import SFTDataset  # noqa: E402
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM  # noqa: E402

SAMPLE_PATH = ROOT / "data" / "sft_sample2k.jsonl"
TOKENIZER_PATH = ROOT / "third_party" / "minimind" / "model"
CKPT_DIR = ROOT / "checkpoints" / "minimind"


# ----------------------------------------------------------------------
# 练习 1：自己写 assistant mask
# ----------------------------------------------------------------------


def my_labels(input_ids: list[int], tokenizer: PreTrainedTokenizerBase) -> list[int]:
    """不看 SFTDataset.generate_labels，自己实现「只对 assistant 的回答算 loss」的 labels。

    规则（和 MiniMind 一致）：
    - 每个 "<|im_start|>assistant\\n" 之后，一直到紧跟着的 "<|im_end|>\\n"（包括这两个 token），label = input_ids 本身
    - 其他位置（system、user、"<|im_start|>assistant\\n" 本身、pad）的 label 都是 -100
    - 如果回答被截断了，没有找到 "<|im_end|>\\n"，就一直标到序列末尾

    提示：先用 tokenizer(..., add_special_tokens=False).input_ids 看看 "<|im_start|>assistant\\n" 和
    "<|im_end|>\\n" 各被切成了哪几个 token 编号，再在 input_ids 里找这两段子序列。
    main 会在 2000 条样本上和 generate_labels 逐条对比。
    """
    bos_id = tokenizer("<|im_start|>assistant\n", add_special_tokens=False).input_ids
    eos_id = tokenizer("<|im_end|>\n", add_special_tokens=False).input_ids
    labels = [-100] * len(input_ids)
    i = 0
    while i < len(input_ids):
        if input_ids[i:i+len(bos_id)] == bos_id:
            s = i + len(bos_id)
            e = s
            while e < len(input_ids):
                if input_ids[e:e+len(eos_id)] == eos_id:
                    break
                labels[e] = input_ids[e]
                e += 1
            for j in range(len(eos_id)):
                if e + j >= len(input_ids):
                    break
                labels[e+j] = input_ids[e+j]
            i = e + len(eos_id)
        else:
            i += 1
    return labels


# ----------------------------------------------------------------------
# 练习 2：把 mask 画出来
# ----------------------------------------------------------------------


def render_mask(input_ids: list[int], labels: list[int], tokenizer: PreTrainedTokenizerBase) -> str:
    """把一条样本解码成文字，算 loss 的部分（label != -100）用 "【" 和 "】" 括起来，pad 部分不要输出。

    例如：<|im_start|>user\\n你好<|im_end|>\\n<|im_start|>assistant\\n【你好！<|im_end|>\\n】

    提示：把连续的、mask 状态相同的 token 分成一段，一段一段地 tokenizer.decode。
    不要一个 token 一个 token 地 decode 再拼起来：一个汉字可能被切成好几个 token，单独 decode 会变成乱码。
    """
    pad_id = tokenizer.pad_token_id
    n = input_ids.index(pad_id) if pad_id in input_ids else len(input_ids)
    input_ids, labels = input_ids[:n], labels[:n]
    ans = ""
    s = 0
    i = 0
    while i < len(input_ids):
        if labels[i] != -100:
            ans += tokenizer.decode(input_ids[s:i])
            j = i
            while j < len(input_ids) and labels[j] != -100:
                j += 1
            ans += '【' + tokenizer.decode(input_ids[i:j]) + '】'
            s = j
            i = j
        else:
            i += 1
    if s < i:
        ans += tokenizer.decode(input_ids[s:i])
    return ans

# ----------------------------------------------------------------------
# 练习 3：SFT 数据里，有多少 token 真正在算 loss
# ----------------------------------------------------------------------


def sft_stats(dataset: SFTDataset, pad_id: int) -> dict[str, float]:
    """遍历 dataset 的每一条样本（dataset[i] 返回 (input_ids, labels)，都是长度 max_length 的张量），返回：

    - "loss_ratio"：算 loss 的 token 数 ÷ 所有位置数（样本数 × max_length）
    - "pad_ratio"：pad 的位置数 ÷ 所有位置数
    - "truncated_ratio"：被截断的样本占比。提示：没被截断的样本末尾一定是 pad；末尾不是 pad，就当它被截断了
    - "no_loss_ratio"：一个算 loss 的 token 都没有的样本占比
    """
    N = len(dataset) # 样本数
    max_length = None
    loss_token = 0
    pad_token = 0
    truncated_sample = 0
    no_loss_sample = 0
    for input_ids, labels in dataset:
        if max_length is None:
            max_length = len(input_ids)
        pad_token += (input_ids == pad_id).sum().item()
        loss_cnt = (labels != -100).sum().item()
        if input_ids[-1] != pad_id:
            truncated_sample += 1
        if loss_cnt == 0:
            no_loss_sample += 1
        loss_token += loss_cnt
    return {
        "loss_ratio": loss_token / (N * max_length),
        "pad_ratio": pad_token / (N * max_length),
        "truncated_ratio": truncated_sample / N,
        "no_loss_ratio": no_loss_sample / N
    }

# ----------------------------------------------------------------------
# 练习 4：预训练模型和 SFT 模型，用不用 chat template
# ----------------------------------------------------------------------


def chat(model: MiniMindForCausalLM, tokenizer: PreTrainedTokenizerBase, prompt: str, use_template: bool,
         max_new_tokens: int = 80) -> str:
    """让模型续写，返回新生成部分的文字（保留特殊 token，这样能看到它有没有输出 <|im_end|>）。

    - use_template=False：输入是 bos_token + prompt，和 eval_llm.py 测预训练模型的方式一样
    - use_template=True：用 tokenizer.apply_chat_template 把 [{"role": "user", "content": prompt}] 套上模板，
      记得 add_generation_prompt=True，并用 tokenize=False 先拿到字符串看一眼
    - 用贪心解码：model.generate(..., do_sample=False, max_new_tokens=max_new_tokens)，
      它返回的是「输入 + 新生成」的完整序列，只 decode 新生成的部分
    """
    if use_template:
        inputs = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)
    else:
        inputs = tokenizer.bos_token + prompt
    inputs = tokenizer(inputs, return_tensors="pt", add_special_tokens=False)
    
    generated_ids = model.generate(
            inputs=inputs["input_ids"], do_sample=False, max_new_tokens=max_new_tokens
        )
    response = tokenizer.decode(generated_ids[0][len(inputs["input_ids"][0]):])
    return response

# ----------------------------------------------------------------------
# 下面不用改
# ----------------------------------------------------------------------


def load_model(name: str) -> MiniMindForCausalLM | None:
    path = CKPT_DIR / f"{name}_768.pth"
    if not path.exists():
        return None
    model = MiniMindForCausalLM(MiniMindConfig())
    model.load_state_dict(torch.load(path, map_location="cpu"), strict=True)
    return model.float().eval()


def main() -> None:
    tok = AutoTokenizer.from_pretrained(str(TOKENIZER_PATH))
    random.seed(0)  # SFTDataset 里随机加 system prompt、随机去掉空的 <think>，固定种子让结果可复现
    ds = SFTDataset(str(SAMPLE_PATH), tok, max_length=768)

    print("== 练习 1：assistant mask ==")
    n_bad = 0
    for i in range(len(ds)):
        input_ids = ds[i][0].tolist()
        if my_labels(input_ids, tok) != ds.generate_labels(input_ids):
            n_bad += 1
    print(f"{len(ds)} 条样本里，和 generate_labels 不一致的有 {n_bad} 条（应为 0）")

    print("\n== 练习 2：把 mask 画出来（【】里是算 loss 的部分） ==")
    for i in (0, 3):
        input_ids, labels = (t.tolist() for t in ds[i])
        print(f"--- 样本 {i} ---")
        print(render_mask(input_ids, labels, tok)[:1200])

    print("\n== 练习 3：SFT 数据统计 ==")
    for k, v in sft_stats(ds, tok.pad_token_id).items():
        print(f"{k}: {v:.1%}")

    print("\n== 练习 4：生成对比 ==")
    prompts = ["你有什么特长？", "为什么天空是蓝色的", "请介绍一下北京"]
    for name in ("pretrain", "full_sft"):
        model = load_model(name)
        if model is None:
            print(f"[{name}] 没有找到 {CKPT_DIR / (name + '_768.pth')}，跳过")
            continue
        for use_template in (False, True):
            print(f"\n[{name}，{'套 chat template' if use_template else '不套模板'}]")
            for p in prompts:
                print(f"💬 {p}\n🤖 {chat(model, tok, p, use_template)!r}")


if __name__ == "__main__":
    main()
