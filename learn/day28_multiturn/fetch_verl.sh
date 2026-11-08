#!/usr/bin/env bash
# 拉 verl v0.9.1 里多轮工具调用相关的源码和文档到 third_party/verl-read/multiturn/。
# third_party/ 被 gitignore，本地阅读用。
set -euo pipefail

DEST="$(cd "$(dirname "$0")/../.." && pwd)/third_party/verl-read/multiturn"
mkdir -p "$DEST"
BASE="https://raw.githubusercontent.com/verl-project/verl/v0.9.1"

fetch() {  # fetch <repo 路径> <本地文件名>
  curl -sfL --max-time 40 "$BASE/$1" -o "$DEST/$2" && echo "OK  $2"
}

# 文档
fetch "docs/sglang_multiturn/multiturn.rst"           "doc_multiturn.rst"
fetch "docs/sglang_multiturn/sandbox_fusion.rst"      "doc_sandbox_fusion.rst"
# agent loop
fetch "verl/experimental/agent_loop/agent_loop.py"    "agent_loop.py"
fetch "verl/experimental/agent_loop/tool_agent_loop.py" "tool_agent_loop.py"
fetch "verl/experimental/agent_loop/tool_parser.py"   "tool_parser.py"
fetch "verl/experimental/agent_loop/utils.py"         "agent_loop_utils.py"
fetch "verl/experimental/agent_loop/__init__.py"      "agent_loop_init.py"
# 工具接口
fetch "verl/tools/base_tool.py"                       "base_tool.py"
fetch "verl/tools/function_tool.py"                   "function_tool.py"
fetch "verl/tools/schemas.py"                         "tool_schemas.py"
fetch "verl/tools/tool_registry.py"                   "tool_registry.py"
# 数据和测试（看真实用法）
fetch "examples/data_preprocess/gsm8k_multiturn_w_tool.py" "prep_gsm8k_multiturn.py"
fetch "examples/data_preprocess/gsm8k_tool_agent_loop.py"  "prep_gsm8k_tool_agent_loop.py"
fetch "tests/experimental/agent_loop/test_call_tool_on_cpu.py" "test_call_tool.py"
fetch "tests/tools/test_function_tool_on_cpu.py"      "test_function_tool.py"

echo "拉到 $DEST"
