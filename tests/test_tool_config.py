"""校验 verl 的工具配置文件（Day 30）。

不导入 verl（本地没装），只检查结构符合 ``tool_registry.initialize_tools_from_config``
的要求：``tools[].class_name`` / ``config.type == "native"`` / ``tool_schema`` 的 OpenAI 形状。
"""

from __future__ import annotations

from pathlib import Path

import yaml

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "tools" / "python_tool.yaml"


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
