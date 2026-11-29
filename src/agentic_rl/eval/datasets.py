"""评测数据加载（Day 17）。

数据集不进仓库（见 AGENTS.md），所以这里只负责把**已经下载到本地/数据盘**的文件
读成统一的 :class:`Problem` 列表。支持两种格式：

- ``.jsonl``：一行一个样本，``json.loads`` 即可；
- ``.parquet``：用 pyarrow 读，verl 的数据预处理（Day 23）也是 parquet，提前对齐。

字段兼容：GSM8K 用 ``question`` / ``answer``，MATH 和 MATH-500 用 ``problem`` /
``answer``（``solution`` 只是参考，不参与判分）。GSM8K 的 ``answer`` 形如
``"....\\n#### 18"``，标准答案要取 ``####`` 后面那段，这里直接复用 Day 16 的抽取器，
保证“训练时判分”和“评测时判分”是同一个函数。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from agentic_rl.rewards.answer import extract_gsm8k_answer

DatasetName = Literal["gsm8k", "math"]


@dataclass(frozen=True)
class Problem:
    """一道题。``id`` 用于把生成结果和题目对齐、以及断点续跑。"""

    id: str
    question: str
    gold: str
    dataset: DatasetName


def _read_rows(path: Path) -> list[dict]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows = []
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    if suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    raise ValueError(f"不支持的文件格式：{path}（只支持 .jsonl / .parquet）")


def _message_text(messages: object) -> str:
    """从 chat 消息列表里取最后一条 user 内容（verl 的 ``prompt`` 字段就是这个形状）。"""
    if not isinstance(messages, list):
        return ""
    for message in reversed(messages):
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
    return ""


def _question_of(row: dict) -> str:
    for key in ("question", "problem"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    # verl 预处理后的 parquet（Day 23 起训练用的口径）：题面在 extra_info 里，prompt 是 chat 列表。
    # 优先用 extra_info.question，保证「评测题面」与基线一致，不被 chat 模板包一层。
    extra = row.get("extra_info")
    if isinstance(extra, dict):
        for key in ("question", "problem", "prompt"):
            value = extra.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    value = row.get("prompt")
    if isinstance(value, str) and value.strip():
        return value.strip()
    text = _message_text(value)
    if text:
        return text
    raise KeyError(f"样本里找不到题面字段（question/problem/prompt）：{list(row)}")


def _gold_of(row: dict, dataset: DatasetName) -> str:
    answer = row.get("answer") or row.get("final_answer")
    if not answer and isinstance(row.get("reward_model"), dict):
        # verl 的 rule reward 把标准答案放在 reward_model.ground_truth
        answer = row["reward_model"].get("ground_truth") or row["reward_model"].get("answer")
    if not answer and isinstance(row.get("extra_info"), dict):
        answer = row["extra_info"].get("answer") or row["extra_info"].get("final_answer")
    answer = str(answer).strip() if answer is not None else ""
    if dataset == "gsm8k":
        extracted = extract_gsm8k_answer(answer)
        if extracted is not None:
            return extracted
    return answer


def load_problems(
    path: str | Path,
    dataset: DatasetName = "gsm8k",
    *,
    limit: int | None = None,
) -> list[Problem]:
    """读取评测集。``limit`` 用于本地/冒烟测试只跑前几条。"""
    path = Path(path)
    rows = _read_rows(path)
    if limit is not None:
        rows = rows[:limit]

    problems: list[Problem] = []
    for index, row in enumerate(rows):
        raw_id = row.get("id", row.get("unique_id", index))
        if raw_id is None:
            extra = row.get("extra_info")
            if isinstance(extra, dict):
                raw_id = extra.get("index", index)
            else:
                raw_id = index
        problems.append(
            Problem(
                id=str(raw_id),
                question=_question_of(row),
                gold=_gold_of(row, dataset),
                dataset=dataset,
            )
        )
    return problems
