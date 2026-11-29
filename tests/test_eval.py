"""评测流程的单元测试（Day 17）。本地不需要 GPU / vLLM。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentic_rl.eval.datasets import Problem, load_problems
from agentic_rl.eval.generate import build_prompt
from agentic_rl.eval.metrics import (
    Completion,
    EvalRecord,
    format_summary,
    load_records,
    save_records,
    summarize,
)
from agentic_rl.eval.run import evaluate

FIXTURES = Path(__file__).parent / "fixtures"


def test_load_problems_gsm8k_strips_gold():
    problems = load_problems(FIXTURES / "gsm8k_sample.jsonl", "gsm8k")
    assert len(problems) == 6
    assert problems[0].id == "0"
    assert problems[0].gold == "18"
    assert problems[2].gold == "70000"
    assert problems[0].dataset == "gsm8k"
    # 题面不能带训练集里的解题过程
    assert "####" not in problems[0].question


def test_load_problems_limit():
    problems = load_problems(FIXTURES / "gsm8k_sample.jsonl", "gsm8k", limit=2)
    assert [p.id for p in problems] == ["0", "1"]


def test_load_problems_parquet(tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    table = pyarrow.table(
        {"problem": ["What is 2+2?", "What is 3*3?"], "answer": ["4", "9"]}
    )
    path = tmp_path / "math.parquet"
    pq.write_table(table, path)

    problems = load_problems(path, "math")
    assert [p.question for p in problems] == ["What is 2+2?", "What is 3*3?"]
    assert [p.gold for p in problems] == ["4", "9"]
    # MATH 的 answer 本身就是最终答案，不做 #### 抽取
    assert problems[0].dataset == "math"


def test_load_problems_verl_parquet(tmp_path):
    """verl 预处理后的 parquet（prompt 是 chat 列表、答案在 reward_model/extra_info 里）。

    2026-11-29：E8 收尾评测直接拿 `data/processed/gsm8k_test.parquet` 跑，
    旧加载器只认顶层 `question/problem/prompt` 字符串，1319 条全部 KeyError。
    """
    pyarrow = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    table = pyarrow.table(
        {
            "data_source": ["openai/gsm8k"],
            "prompt": [[{"role": "system", "content": "be careful"},
                        {"role": "user", "content": "Janet 卖鸭蛋，赚多少？"}]],
            "reward_model": [{"style": "rule", "ground_truth": "18"}],
            "extra_info": [{"split": "test", "index": 0,
                            "question": "Janet 卖鸭蛋，赚多少？",
                            "answer": "算一下\n#### 18"}],
        }
    )
    path = tmp_path / "gsm8k_test.parquet"
    pq.write_table(table, path)

    problems = load_problems(path, "gsm8k")
    assert len(problems) == 1
    # 用 extra_info.question 而不是 chat 列表里的那条，保证题面与基线一致
    assert problems[0].question == "Janet 卖鸭蛋，赚多少？"
    assert problems[0].gold == "18"
    assert problems[0].id == "0"


def test_load_problems_prompt_messages_fallback(tmp_path):
    """连 extra_info 都没有时，退回到 prompt 列表里最后一条 user 内容。"""
    path = tmp_path / "math.jsonl"
    path.write_text(
        '{"prompt": [{"role": "user", "content": "What is 2+2?"}], "answer": "4"}\n',
        encoding="utf-8",
    )
    problems = load_problems(path, "math")
    assert problems[0].question == "What is 2+2?"
    assert problems[0].gold == "4"


def test_load_problems_rejects_unknown_suffix(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("question,answer\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_problems(path)


def test_evaluate_with_canned_responses(tmp_path):
    problems = load_problems(FIXTURES / "gsm8k_sample.jsonl", "gsm8k")
    canned = {}
    for line in (FIXTURES / "responses_gsm8k.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        canned[row["id"]] = [
            Completion(text=item) if isinstance(item, str) else Completion(**item)
            for item in row["responses"]
        ]
    out = tmp_path / "eval.jsonl"

    def generate(prompts):
        return [canned[p.id] for p in problems]

    records, summary = evaluate(
        problems, generate, prompt_fn=lambda p: p.question, out_path=out
    )

    assert summary.n == 6
    # id 0、1 对；2 错；3 歧义；4 空；5 截断
    assert summary.accuracy == pytest.approx(2 / 6)
    assert summary.num_errors == 2  # empty_response + truncated
    assert summary.num_truncated == 1
    assert summary.avg_tool_calls == 0.0
    assert summary.avg_turns == 1.0

    # 明细落盘，能原样读回
    saved = load_records(out)
    assert len(saved) == 6
    assert [r.id for r in saved] == ["0", "1", "2", "3", "4", "5"]
    assert saved[3].correct is False  # 两个不同 boxed → 歧义判错
    assert saved[4].error == "empty_response"
    assert saved[5].error == "truncated"
    assert saved[5].finish_reason == "length"
    assert saved[5].truncated is True


def test_evaluate_n_samples(tmp_path):
    problems = [Problem(id="0", question="1+1?", gold="2", dataset="gsm8k")]
    responses = [["\\boxed{2}", "\\boxed{3}", "no idea"]]

    records, summary = evaluate(
        problems, lambda prompts: responses, prompt_fn=lambda p: p.question
    )

    assert [r.sample_idx for r in records] == [0, 1, 2]
    assert summary.n == 3
    assert summary.accuracy == pytest.approx(1 / 3)


def test_evaluate_rejects_wrong_response_count():
    problems = [
        Problem(id="0", question="q0", gold="1", dataset="gsm8k"),
        Problem(id="1", question="q1", gold="1", dataset="gsm8k"),
    ]
    with pytest.raises(ValueError):
        evaluate(
            problems,
            lambda prompts: [["\\boxed{1}"]],  # 少了一条
            prompt_fn=lambda p: p.question,
        )


def test_evaluate_passes_prompt_fn_output_to_generate():
    problems = [
        Problem(id="0", question="q0", gold="1", dataset="gsm8k"),
        Problem(id="1", question="q1", gold="2", dataset="gsm8k"),
    ]
    seen: list[list[str]] = []

    def generate(prompts):
        seen.append(list(prompts))
        return [["\\boxed{1}"], ["\\boxed{2}"]]

    records, _ = evaluate(
        problems, generate, prompt_fn=lambda p: f"<{p.id}> {p.question}"
    )
    assert seen == [["<0> q0", "<1> q1"]]
    assert [r.id for r in records] == ["0", "1"]


def test_evaluate_survives_grading_exception(monkeypatch):
    import agentic_rl.eval.run as run_module

    def boom(*args, **kwargs):
        raise RuntimeError("grader exploded")

    monkeypatch.setattr(run_module, "grade", boom)
    problems = [Problem(id="0", question="q", gold="1", dataset="gsm8k")]
    records, summary = evaluate(
        problems, lambda prompts: [["\\boxed{1}"]], prompt_fn=lambda p: p.question
    )

    assert summary.num_errors == 1
    assert records[0].error is not None and "grader exploded" in records[0].error


def test_truncated_with_answer_is_not_an_error():
    """答案已经写在前面、只是后面被截断：判对，但 truncated 计数照样要加。"""
    problems = [Problem(id="0", question="q", gold="6", dataset="gsm8k")]
    completion = Completion("21 - 15 = 6. \\boxed{6} and then I keep rambling", "length", 1024)

    records, summary = evaluate(
        problems, lambda prompts: [[completion]], prompt_fn=lambda p: p.question
    )

    assert records[0].correct is True
    assert records[0].error is None
    assert summary.num_truncated == 1


def test_truncated_without_any_answer_is_marked():
    """截断且一个字都没算出来：判错，并记成 truncated（是没写完，不是不会做）。"""
    problems = [Problem(id="0", question="q", gold="6", dataset="gsm8k")]
    completion = Completion(
        "Let me restate the problem carefully before computing anything, because the wording",
        "length",
        1024,
    )

    records, summary = evaluate(
        problems, lambda prompts: [[completion]], prompt_fn=lambda p: p.question
    )

    assert records[0].correct is False
    assert records[0].error == "truncated"
    assert summary.num_errors == 1
    assert summary.num_truncated == 1


def test_truncated_mid_boxed_falls_back_to_last_number():
    """已知的宽松处：GSM8K 抽取器会兜底「最后一行最后一个数字」，所以截断在
    ``\\boxed{6`` 这种位置仍然能判对。accuracy 因此可能略高估，分析时要交叉看
    ``finish_reason == "length"`` 的记录。
    """
    problems = [Problem(id="0", question="q", gold="6", dataset="gsm8k")]
    completion = Completion("so 21 - 15 = 6, therefore \\boxed{6", "length", 1024)

    records, summary = evaluate(
        problems, lambda prompts: [[completion]], prompt_fn=lambda p: p.question
    )

    assert records[0].correct is True
    assert records[0].error is None
    assert summary.num_truncated == 1  # 但截断信号仍然记下来了


def test_format_summary_reports_truncated():
    line = format_summary(
        "gsm8k", summarize([EvalRecord("q", "1", "", False, error="truncated", finish_reason="length")])
    )
    assert "truncated=1" in line
    assert "errors=1" in line


def test_save_and_load_records_roundtrip(tmp_path):
    records = [EvalRecord("q", "1", "\\boxed{1}", True, id="0", dataset="gsm8k")]
    path = save_records(records, tmp_path / "nested" / "r.jsonl")
    assert load_records(path) == records


class _StubTokenizer:
    def __init__(self, accept_thinking: bool = True):
        self.accept_thinking = accept_thinking
        self.calls: list[tuple] = []

    def apply_chat_template(self, messages, **kwargs):
        if "enable_thinking" in kwargs and not self.accept_thinking:
            raise TypeError("unexpected keyword argument 'enable_thinking'")
        self.calls.append((messages, kwargs))
        return "<prompt>"


def test_build_prompt_disables_thinking():
    tokenizer = _StubTokenizer()
    prompt = build_prompt(tokenizer, "What is 2+2?")
    assert prompt == "<prompt>"

    messages, kwargs = tokenizer.calls[0]
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "boxed" in messages[0]["content"]
    assert messages[1]["content"] == "What is 2+2?"
    assert kwargs["enable_thinking"] is False
    assert kwargs["tokenize"] is False
    assert kwargs["add_generation_prompt"] is True


def test_build_prompt_falls_back_without_thinking_flag():
    tokenizer = _StubTokenizer(accept_thinking=False)
    assert build_prompt(tokenizer, "q") == "<prompt>"
    assert "enable_thinking" not in tokenizer.calls[0][1]
