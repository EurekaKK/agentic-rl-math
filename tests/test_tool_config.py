"""校验 verl 的工具配置文件（Day 30）。

不导入 verl（本地没装），只检查结构符合 ``tool_registry.initialize_tools_from_config``
的要求：``tools[].class_name`` / ``config.type == "native"`` / ``tool_schema`` 的 OpenAI 形状。
"""

from __future__ import annotations

from pathlib import Path

import yaml

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "tools" / "python_tool.yaml"
AGENT_LOOP_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "tools" / "agent_loop_debug.yaml"


def load() -> dict:
    return yaml.safe_load(CONFIG.read_text())


def test_yaml_parses_and_has_one_tool():
    data = load()
    assert isinstance(data["tools"], list) and len(data["tools"]) == 1


def test_class_name_is_importable_path():
    tool = load()["tools"][0]
    assert tool["class_name"] == "agentic_rl.tools.python_tool.PythonTool"


def test_config_type_is_native():
    assert load()["tools"][0]["config"]["type"] == "native"


def test_tool_schema_matches_openai_function():
    schema = load()["tools"][0]["tool_schema"]
    assert schema["type"] == "function"
    fn = schema["function"]
    assert fn["name"] == "python"
    assert fn["parameters"]["required"] == ["code"]
    assert "fresh process" in fn["description"]


def test_budget_defaults_present():
    config = load()["tools"][0]["config"]
    for key in ("timeout_s", "memory_mb", "max_output_chars"):
        assert key in config


def test_yaml_schema_matches_python_schema():
    """YAML（训练侧）和 PYTHON_TOOL_SCHEMA（评测侧）必须逐字一致。

    两份分开维护，改了一份忘另一份，baseline 1 和 RL 训练就会拿到不同的工具说明。
    """
    import re

    from agentic_rl.tools.python_tool import PYTHON_TOOL_SCHEMA

    yaml_schema = load()["tools"][0]["tool_schema"]

    def norm(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    assert yaml_schema["function"]["name"] == PYTHON_TOOL_SCHEMA["function"]["name"]
    assert norm(yaml_schema["function"]["description"]) == norm(
        PYTHON_TOOL_SCHEMA["function"]["description"]
    )
    assert (
        yaml_schema["function"]["parameters"]["required"]
        == PYTHON_TOOL_SCHEMA["function"]["parameters"]["required"]
    )


def test_agent_loop_debug_config_registers_target():
    """冒烟用的 agent loop 注册文件：verl 读进来是 list，每项要有 name 和 _target_。"""
    data = yaml.safe_load(AGENT_LOOP_CONFIG.read_text())
    assert isinstance(data, list) and len(data) == 1
    entry = data[0]
    assert entry["name"] == "tool_agent_debug"
    assert entry["_target_"] == "agentic_rl.tools.debug_agent_loop.MaskDebugToolAgentLoop"


def _rendered_args(script: Path) -> list[str]:
    """把启动脚本的参数列表 dry-run 出来（PYTHON=echo NGPU=1），不启动训练。"""
    import os
    import subprocess

    env = {**os.environ, "PYTHON": "echo", "NGPU": "1"}
    out = subprocess.run(
        ["bash", str(script)],
        capture_output=True,
        text=True,
        env=env,
        cwd=script.parents[1],
        check=False,
    )
    return out.stdout.split()


def test_grpo_scripts_render_full_argument_list():
    """续行里的注释会把参数列表从那里截断（2026-11-15 踩过：verl 掉回 n_gpus_per_node=8）。

    这里守住两件事：脚本能渲染出参数、并且渲染结果里确实带上了最后面的 trainer.* 参数。
    """
    root = Path(__file__).resolve().parents[1]
    for name, required in [
        ("grpo_tool_qwen3_1_7b.sh", ["trainer.n_gpus_per_node=1", "trainer.total_training_steps=300"]),
        ("grpo_reasoning_qwen3_1_7b.sh", ["trainer.n_gpus_per_node=1"]),
    ]:
        args = _rendered_args(root / "configs" / name)
        assert len(args) > 50, f"{name} 只渲染出 {len(args)} 个参数，参数列表被截断了"
        for item in required:
            assert item in args, f"{name} 缺 {item}"


def test_no_comment_inside_continued_argument_list():
    """参数列表里不能出现以 # 开头的行：`\\` 续行后接 `#` 会把后面整条逻辑行吃掉。"""
    root = Path(__file__).resolve().parents[1] / "configs"
    for name in ("grpo_tool_qwen3_1_7b.sh", "grpo_reasoning_qwen3_1_7b.sh"):
        lines = (root / name).read_text().splitlines()
        # 取最后一处：脚本里先定义 LAUNCH 数组（也含 verl.trainer.main_ppo 字样），
        # 真正调用在后面。
        start = max(
            i
            for i, line in enumerate(lines)
            if "verl.trainer.main_ppo" in line or line.startswith('"${LAUNCH[@]}"')
        )
        commented = [
            (offset, line)
            for offset, line in enumerate(lines[start + 1 :], start + 2)
            if line.lstrip().startswith("#")
        ]
        assert commented == [], f"{name} 参数列表里有注释行（会截断参数）: {commented[:2]}"
