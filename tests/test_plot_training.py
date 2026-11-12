"""训练曲线脚本的解析测试（Day 31 补充）。

脚本在 ``scripts/`` 下，用 importlib 按路径加载；不画图，只测日志解析和指标选择。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "plot_training.py"


def load_script():
    spec = importlib.util.spec_from_file_location("plot_training", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _line(step: int, **metrics: float) -> str:
    body = " - ".join(f"{key}:{value}" for key, value in metrics.items())
    return f"step:{step} - {body}"


def test_parse_base_log(tmp_path):
    module = load_script()
    log = tmp_path / "train.log"
    log.write_text(
        "\n".join(
            [
                _line(1, **{"critic/score/mean": 0.3, "response_length/mean": 420}),
                "noise line without step",
                _line(2, **{"critic/score/mean": 0.4, "actor/entropy": 0.15}),
            ]
        )
    )
    data = module.parse(log)
    assert data["critic/score/mean"] == [(1, 0.3), (2, 0.4)]
    assert data["response_length/mean"] == [(1, 420.0)]
    assert module.pick_metrics(data) is module.BASE_METRICS


def test_parse_tool_log_selects_tool_metrics(tmp_path):
    module = load_script()
    log = tmp_path / "tool.log"
    log.write_text(
        _line(
            3,
            **{
                "critic/score/mean": 0.35,
                "agent_loop/tool_calls/mean": 1.75,
                "agent_loop/generate_sequences/mean": 22.0,
            },
        )
    )
    data = module.parse(log)
    assert data["agent_loop/tool_calls/mean"] == [(3, 1.75)]
    metrics = module.pick_metrics(data)
    assert metrics is module.TOOL_METRICS
    assert "time spent in tools" in metrics["agent_loop/tool_calls/mean"][0]


def test_rolling_average_window():
    module = load_script()
    steps, raw, smooth = module.rolling([(1, 1.0), (2, 3.0), (3, 5.0)], window=2)
    assert steps == [1, 2, 3] and raw == [1.0, 3.0, 5.0]
    assert smooth == [1.0, 2.0, 4.0]
