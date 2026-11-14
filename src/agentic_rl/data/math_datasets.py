"""数学数据集 → verl parquet（Day 23）。

格式照抄 verl 的 ``examples/data_preprocess/gsm8k.py``（Day 22 读过），每条样本五个字段：

```text
data_source     "openai/gsm8k" / "DigitalLearningGmbH/MATH-lighteval"
prompt          [{"role": "system", ...}, {"role": "user", ...}]
ability         "math"
reward_model    {"style": "rule", "ground_truth": "18"}
extra_info      {"split", "index", "answer", "question", "dataset"}
```

两个和官方示例不同的地方：

1. **prompt 带 system 消息**：官方的 GSM8K 预处理把「按 #### 收尾」的指令拼在题面后面；
   我们统一用 ``COT_SYSTEM_PROMPT``（要求 ``\\boxed{}``），和评测、baseline 0 用的是同一份
   prompt，训练/评测分布才一致。
2. **``extra_info.index`` 必须写**：GRPO 用它把同一道题的 G 条采样归组
   （``core_algos.py:299``）；忘了写默认是 0，整个 batch 会变成一组，不报错但训练信号错。

数据集选型见 ``notes/day17.md``：训练用 GSM8K train + MATH-lighteval train，
评测用 MATH-500。
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from agentic_rl.prompts import COT_SYSTEM_PROMPT
from agentic_rl.rewards.answer import extract_gsm8k_answer, extract_last_boxed

GSM8K_DATASET = "openai/gsm8k"
MATH_DATASET = "DigitalLearningGmbH/MATH-lighteval"
DATA_SOURCES = {"gsm8k": GSM8K_DATASET, "math": MATH_DATASET}

# 粗过滤：题面超过这个字符数的丢掉。没有 tokenizer 时用字符数近似，
# 主要目的是避免个别超长题把 batch 的最长序列拖爆（verl 会按 max_prompt_length 截断）。
MAX_QUESTION_CHARS = 1200


def _read_remote_parquet(repo: str, path: str, *, retries: int = 4) -> list[dict]:
    """直接从镜像下载 parquet 并用 pyarrow 读，绕开 ``datasets`` 库。

    原因：``datasets.load_dataset`` 会先访问 Hub 的 API（镜像上常被限流/不通），
    而 ``/datasets/<repo>/resolve/main/<path>`` 是普通文件下载，稳定得多。
    镜像地址用 ``HF_ENDPOINT`` 覆盖，默认 ``https://hf-mirror.com``。

    国内镜像经常半路断流（``http.client.IncompleteRead``，实测 2026-11-14 两台机器都中招），
    所以带指数退避重试，并把下成功的文件缓存在 ``~/.cache/agentic_rl``：
    同一台机器重复构建数据时不再联网，换机器时可以先把缓存拷过去。
    """
    import io
    import os
    import time
    import urllib.request
    from pathlib import Path

    import pyarrow.parquet as pq

    cache_dir = Path(os.environ.get("AGENTIC_RL_CACHE_DIR", Path.home() / ".cache" / "agentic_rl"))
    cache = cache_dir / f"{repo.replace('/', '_')}_{Path(path).name}"
    if cache.exists():
        return pq.read_table(cache).to_pylist()

    base = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
    url = f"{base}/datasets/{repo}/resolve/main/{path}"
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 - 固定镜像
                payload = response.read()
            break
        except Exception as exc:  # IncompleteRead / 超时 / 5xx 都重试
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(2**attempt)
    else:
        raise RuntimeError(f"下载 {url} 失败（{retries} 次）：{last_error}") from last_error

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(payload)
    return pq.read_table(io.BytesIO(payload)).to_pylist()


def load_gsm8k(split: str = "train") -> list[dict[str, str]]:
    """加载 ``openai/gsm8k``，返回 ``question`` / ``answer``。

    ``answer`` 是带 ``#### 18`` 的完整答案，``build_records`` 再去抽数字。
    """
    rows = _read_remote_parquet(
        "openai/gsm8k", f"main/{split}-00000-of-00001.parquet"
    )
    return [{"question": row["question"], "answer": row["answer"]} for row in rows]


def load_math(
    split: str = "train",
    limit: int | None = None,
    seed: int = 42,
) -> list[dict[str, str]]:
    """加载 ``DigitalLearningGmbH/MATH-lighteval``。

    注意这个数据集**没有 answer 字段**，只有 ``problem`` + ``solution``：
    ground truth 要从 solution 里抽最后一个 ``\\boxed{}``（和 verl 的官方预处理一致）。

    ``limit`` 只取子集，控制训练时长；固定种子、保持原始顺序，保证可复现。
    """
    rows = _read_remote_parquet(
        "DigitalLearningGmbH/MATH-lighteval",
        f"data/{split}-00000-of-00001.parquet",
    )
    items = [{"question": row["problem"], "answer": row["solution"]} for row in rows]
    if limit is not None and limit < len(items):
        picked = random.Random(seed).sample(range(len(items)), limit)
        items = [items[index] for index in sorted(picked)]
    return items


def build_records(
    rows: list[dict[str, str]],
    dataset: str,
    *,
    split: str = "train",
    system_prompt: str = COT_SYSTEM_PROMPT,
    extra_extra_info: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """把 ``question``/``answer`` 行转成 verl 的样本字典。

    ``system_prompt`` 和 ``extra_extra_info`` 是给工具版数据（Day 30）复用的入口：
    工具版只换 system prompt、并在 ``extra_info`` 里加上 ``tools_kwargs``。

    - 题面去重（同一道题只留第一条）、过滤超长题面；
    - ``ground_truth`` 用**抽取后**的答案：GSM8K 走 ``extract_gsm8k_answer``
      （``#### 18`` → ``18``），MATH 从 solution 里抽最后一个 ``\\boxed{}``
      （这个数据集没有 answer 字段）；
    - 抽不出答案的样本直接丢掉——留着只会让 reward 恒为 0，浪费训练；
    - ``index`` 连续编号，从 0 开始。
    """
    if dataset not in DATA_SOURCES:
        raise ValueError(f"未知数据集 {dataset}，只支持 {sorted(DATA_SOURCES)}")

    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        question = " ".join(str(row["question"]).split())
        if not question or question in seen or len(question) > MAX_QUESTION_CHARS:
            continue

        if dataset == "gsm8k":
            gold = extract_gsm8k_answer(str(row["answer"]))
        else:
            # MATH 的 ``answer`` 传进来的是 solution 全文，抽最后一个 boxed
            gold = extract_last_boxed(str(row["answer"]))
        if not gold:
            continue

        seen.add(question)
        index = len(records)
        records.append(
            {
                "data_source": DATA_SOURCES[dataset],
                "prompt": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": question},
                ],
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": gold},
                "extra_info": {
                    "split": split,
                    "index": index,
                    "answer": str(row["answer"]),
                    "question": question,
                    "dataset": dataset,
                    **(extra_extra_info or {}),
                },
            }
        )
    return records


def write_parquet(records: list[dict[str, Any]], path: str | Path) -> Path:
    """写 verl 能直接读的 parquet（``RLHFDataset`` 用 pyarrow 读）。"""
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(records), path)
    return path


def to_verl_parquet(
    dataset: str,
    out_dir: Path,
    *,
    split: str = "train",
    limit: int | None = None,
    seed: int = 42,
) -> Path:
    """加载 + 转换 + 落盘，返回 parquet 路径。

    文件名固定成 ``{dataset}_{split}.parquet``，verl 的启动脚本按这个路径传
    ``data.train_files`` / ``data.val_files``。
    """
    if dataset == "gsm8k":
        rows = load_gsm8k(split)
    elif dataset == "math":
        rows = load_math(split, limit=limit, seed=seed)
    else:
        raise ValueError(f"未知数据集 {dataset}，只支持 {sorted(DATA_SOURCES)}")

    records = build_records(rows, dataset, split=split)
    if limit is not None:
        records = records[:limit]
    return write_parquet(records, Path(out_dir) / f"{dataset}_{split}.parquet")
