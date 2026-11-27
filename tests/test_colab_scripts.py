"""测试 Colab 稳定训练脚本与 Notebook 的防断连、退出码透传与断点同步逻辑。"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_COLAB = REPO_ROOT / "scripts" / "colab" / "train_colab.sh"
NOTEBOOK = REPO_ROOT / "notebooks" / "colab_agentic_rl.ipynb"


def test_notebook_has_no_pipe_tail_and_unpacks_before_setup():
    """Notebook Cell 不能再用 `| tail -N`（会吞报错退出码并导致长任务全程 0 输出超时）。"""
    nb = json.loads(NOTEBOOK.read_text())
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for idx, src in enumerate(code_cells):
        assert "| tail" not in src, f"Cell #{idx} 仍含 `| tail` 管道（会吞退出码并阻塞输出）: {src}"

    setup_cells = [s for s in code_cells if "setup_colab.sh" in s]
    assert len(setup_cells) == 1
    setup_src = setup_cells[0]
    assert setup_src.index("tar -xzf") < setup_src.index("setup_colab.sh"), (
        "运行 setup_colab.sh 前必须先解压 agentic_rl.tgz"
    )

    smoke_cells = [s for s in code_cells if "STEPS=2" in s]
    assert len(smoke_cells) == 1
    assert "RUN=grpo_tool_smoke" in smoke_cells[0], "冒烟必须使用独立 RUN=grpo_tool_smoke 避免污染正式训练"


def test_train_colab_propagates_nonzero_exit_code_and_prints_log(tmp_path: Path):
    """训练进程崩溃时，train_colab.sh 必须返回非 0 退出码并把报错日志打到标准输出。"""
    fake_train = tmp_path / "fake_fail.sh"
    fake_train.write_text(
        "#!/usr/bin/env bash\n"
        "echo 'step:1 starting...'\n"
        "echo 'RuntimeError: synthetic OOM failure'\n"
        "exit 42\n"
    )
    fake_train.chmod(0o755)

    env = {
        **os.environ,
        "ROOT": str(REPO_ROOT),
        "RUN": "unit_fail",
        "OUT_DIR": str(tmp_path / "ckpt"),
        "LOG_DIR": str(tmp_path / "logs"),
        "RES_DIR": str(tmp_path / "results"),
        "DRIVE": str(tmp_path / "drive"),
        "TRAIN_SCRIPT": str(fake_train),
        "HEARTBEAT_SEC": "1",
        "AUTO_FINISH": "0",
    }
    res = subprocess.run(
        ["bash", str(TRAIN_COLAB)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert res.returncode == 42, f"期望透传退出码 42，实际得到 {res.returncode}\n{res.stdout}\n{res.stderr}"
    assert "RuntimeError: synthetic OOM failure" in res.stdout


def test_train_colab_syncs_latest_ckpt_and_prunes_old_on_drive(tmp_path: Path):
    """写完新 step 后应同步到 Drive，并清理 Drive 上旧的 21GB 分片只保留最新 1 个。"""
    out_dir = tmp_path / "ckpt"
    drive_dir = tmp_path / "drive"
    drive_dir.mkdir(parents=True)
    # 预先在 Drive 放一个旧分片 global_step_25，验证新分片 global_step_50 同步后旧分片被删掉
    old_drv_step = drive_dir / "checkpoints" / "unit_sync" / "global_step_25"
    old_drv_step.mkdir(parents=True)
    (old_drv_step / "dummy.pt").write_text("old")
    (drive_dir / "checkpoints" / "unit_sync" / "latest_checkpointed_iteration.txt").write_text("25\n")

    fake_train = tmp_path / "fake_ok.sh"
    fake_train.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'mkdir -p "${OUT_DIR}/global_step_50/actor"\n'
        'echo "weights50" > "${OUT_DIR}/global_step_50/actor/model.pt"\n'
        'echo "50" > "${OUT_DIR}/latest_checkpointed_iteration.txt"\n'
        "echo 'step:50 - actor/kl_loss:0.009'\n"
        "sleep 2\n"
    )
    fake_train.chmod(0o755)

    env = {
        **os.environ,
        "ROOT": str(REPO_ROOT),
        "RUN": "unit_sync",
        "OUT_DIR": str(out_dir),
        "LOG_DIR": str(tmp_path / "logs"),
        "RES_DIR": str(tmp_path / "results"),
        "DRIVE": str(drive_dir),
        "TRAIN_SCRIPT": str(fake_train),
        "HEARTBEAT_SEC": "1",
        "RESUME_FROM_DRIVE": "0",
        "AUTO_FINISH": "0",
    }
    res = subprocess.run(
        ["bash", str(TRAIN_COLAB)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert res.returncode == 0, f"训练应正常退出: {res.stdout}\n{res.stderr}"
    drv_ckpt_root = drive_dir / "checkpoints" / "unit_sync"
    assert (drv_ckpt_root / "global_step_50" / "actor" / "model.pt").read_text().strip() == "weights50"
    assert not (drv_ckpt_root / "global_step_25").exists(), "Drive 上的旧分片 global_step_25 应被自动清理"


def test_train_colab_restores_checkpoint_from_drive_on_fresh_session(tmp_path: Path):
    """新会话本地无 checkpoint 时，应自动从 Drive 拉回最新 step 供 resume_mode=auto 续跑。"""
    out_dir = tmp_path / "ckpt_fresh"
    drive_dir = tmp_path / "drive"
    drv_step = drive_dir / "checkpoints" / "unit_resume" / "global_step_75" / "actor"
    drv_step.mkdir(parents=True)
    (drv_step / "model.pt").write_text("from_drive_75")
    (drive_dir / "checkpoints" / "unit_resume" / "latest_checkpointed_iteration.txt").write_text("75\n")

    fake_train = tmp_path / "fake_resume.sh"
    fake_train.write_text(
        "#!/usr/bin/env bash\n"
        'test -f "${OUT_DIR}/global_step_75/actor/model.pt"\n'
        'test "$(cat "${OUT_DIR}/latest_checkpointed_iteration.txt")" = "75"\n'
        "echo 'resumed from 75 successfully'\n"
    )
    fake_train.chmod(0o755)

    env = {
        **os.environ,
        "ROOT": str(REPO_ROOT),
        "RUN": "unit_resume",
        "OUT_DIR": str(out_dir),
        "LOG_DIR": str(tmp_path / "logs"),
        "RES_DIR": str(tmp_path / "results"),
        "DRIVE": str(drive_dir),
        "TRAIN_SCRIPT": str(fake_train),
        "HEARTBEAT_SEC": "1",
        "RESUME_FROM_DRIVE": "1",
        "AUTO_FINISH": "0",
    }
    res = subprocess.run(
        ["bash", str(TRAIN_COLAB)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert res.returncode == 0, f"断点恢复测试失败: {res.stdout}\n{res.stderr}"
    assert "从 Drive 恢复断点 global_step_75" in res.stdout


def test_train_colab_forwards_tool_reward_weight_to_train_script(tmp_path: Path):
    """Day 34 消融：TOOL_REWARD_WEIGHT 必须透传到内层训练脚本，否则塑形组会静默变成 0。"""
    seen = tmp_path / "seen_weight.txt"
    fake_train = tmp_path / "fake_dump.sh"
    fake_train.write_text(
        "#!/usr/bin/env bash\n"
        f'echo "${{TOOL_REWARD_WEIGHT:-MISSING}}" > {seen}\n'
        "exit 0\n"
    )
    fake_train.chmod(0o755)

    env = {
        **os.environ,
        "ROOT": str(REPO_ROOT),
        "RUN": "unit_wtool",
        "OUT_DIR": str(tmp_path / "ckpt"),
        "LOG_DIR": str(tmp_path / "logs"),
        "RES_DIR": str(tmp_path / "results"),
        "DRIVE": str(tmp_path / "drive"),
        "TRAIN_SCRIPT": str(fake_train),
        "TOOL_REWARD_WEIGHT": "0.1",
        "HEARTBEAT_SEC": "1",
        "AUTO_FINISH": "0",
    }
    res = subprocess.run(
        ["bash", str(TRAIN_COLAB)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    assert "TOOL_REWARD_WEIGHT=0.1" in res.stdout, "启动日志应回显工具奖励权重"
    assert seen.read_text().strip() == "0.1", "内层训练脚本收到的 TOOL_REWARD_WEIGHT 被丢掉了"


def test_eval_colab_tags_output_when_turns_differ_from_main(tmp_path: Path):
    """S1 干预评测（--max-turns 1）不能覆盖主实验的 step140 明细。

    2026-11-20 发现的真坑：tool 模式输出名原本只有 dataset + checkpoint，
    换个 MAX_TURNS 重跑就会把 Day 33 的证据文件直接冲掉。
    """
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    # 假的评测脚本：只打印一行 acc，让看门狗跑完就退出
    (root / "scripts" / "eval_react.py").write_text("print('acc=0.500 n=2')\n")
    fake_python = tmp_path / "python"
    fake_python.write_text("#!/usr/bin/env bash\nexit 0\n")
    fake_python.chmod(0o755)

    env = {
        **os.environ,
        "ROOT": str(root),
        "RES": str(tmp_path / "results"),
        "DRIVE": str(tmp_path / "no_drive"),
        "PATH": f"{tmp_path}:{os.environ.get('PATH', '')}",
        "MAX_TURNS": "1",
        "HEARTBEAT_SEC": "1",
    }
    res = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "colab" / "eval_colab.sh"), "react", "gsm8k"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    out_dir = tmp_path / "results"
    assert (out_dir / "react_gsm8k_turns1.log").exists(), "改了口径必须加 _turns1 后缀"
    assert not (out_dir / "react_gsm8k.log").exists(), "默认名不能被 MAX_TURNS=1 的运行占用"


def test_eval_colab_accepts_max_tokens_override():
    """评测端单轮上限 1024 与训练端 3072 不一致（notes/day34.md §8.2），要能加 --max-tokens 复核。"""
    script = (REPO_ROOT / "scripts" / "colab" / "eval_colab.sh").read_text()
    assert "--max-tokens" in script
    assert "MAX_TOKENS" in script


def test_prompt_variants_exist_and_differ():
    """S1.5 prompt 消融：三个变体必须真的不同，且 plan_first 里要有「先写计划」的要求。"""
    import sys

    sys.path.insert(0, str(REPO_ROOT / "src"))
    from agentic_rl.prompts import TOOL_PROMPT_VARIANTS

    assert {"default", "plan_first", "selective", "cot_first", "plain", "family_hint"} <= set(
        TOOL_PROMPT_VARIANTS
    )
    base = TOOL_PROMPT_VARIANTS["default"]
    plan = TOOL_PROMPT_VARIANTS["plan_first"]
    selective = TOOL_PROMPT_VARIANTS["selective"]
    assert plan.startswith(base) and len(plan) > len(base)
    assert selective.startswith(plan) and len(selective) > len(plan)
    assert "plan" in plan.lower()
    assert "tool call" in selective.lower()
    cot_first = TOOL_PROMPT_VARIANTS["cot_first"]
    assert "continuous" in cot_first.lower(), "cot_first 必须要求连续推理"
    assert "do not\nrestart" in cot_first.lower() or "do not" in cot_first.lower()
    # E8-P1：family_hint 必须在 default 之上，且同时给出「该调 / 不该调」两侧依据
    family_hint = TOOL_PROMPT_VARIANTS["family_hint"]
    assert family_hint.startswith(base) and len(family_hint) > len(base)
    assert "does not need the tool" in family_hint.lower()
    assert "do not default to calling the tool" in family_hint.lower()


def test_eval_cli_and_colab_script_expose_prompt_variant():
    """变体必须能通过 CLI 和 Colab 脚本配置，且输出名带变体后缀（否则会覆盖 default 的结果）。"""
    ev = (REPO_ROOT / "scripts" / "eval_react.py").read_text()
    assert "--prompt-variant" in ev
    assert "TOOL_PROMPT_VARIANTS[args.prompt_variant]" in ev

    colab = (REPO_ROOT / "scripts" / "colab" / "eval_colab.sh").read_text()
    assert "PROMPT_VARIANT" in colab
    assert '_${PROMPT_VARIANT}"' in colab or "${OUT_TAG}_${PROMPT_VARIANT}" in colab
    assert 'PROMPT_ARG=(--prompt-variant "${PROMPT_VARIANT}"' in colab
    assert "MAX_MODEL_LEN" in colab, "多轮上下文上限必须能从环境覆盖（4096 会打挂评测）"


def test_no_tool_schema_flag_is_exposed_and_tagged():
    """S1.7：schema 隔离实验必须能关掉 tools=，且输出名带 noschema（否则覆盖 cot_first 结果）。"""
    ev = (REPO_ROOT / "scripts" / "eval_react.py").read_text()
    assert "--no-tool-schema" in ev
    assert "tools=None if args.no_tool_schema" in ev

    colab = (REPO_ROOT / "scripts" / "colab" / "eval_colab.sh").read_text()
    assert "TOOL_SCHEMA" in colab
    assert "_noschema" in colab
    assert "PROMPT_ARG+=(--no-tool-schema)" in colab


def test_eval_colab_allows_custom_data_file():
    """E1 用自建题集，但要走同一套 gsm8k 数值判分；脚本必须支持 DATA_FILE 覆盖。"""
    script = (REPO_ROOT / "scripts" / "colab" / "eval_colab.sh").read_text()
    assert 'DATA_FILE=${DATA_FILE:-}' in script, "set -u 下必须给默认值，否则没设就崩"
    assert 'FILE="${DATA_FILE}"' in script and 'DATASET="gsm8k"' in script, "自建题集要沿用 gsm8k 数值判分，否则 MATH 抽取器读不懂 #### N 导致全 0"


def test_eval_colab_supports_tag_suffix():
    """E1/E2/E3 要在同一模式下产出多份结果，靠 TAG 区分；否则会覆盖主实验明细。"""
    script = (REPO_ROOT / "scripts" / "colab" / "eval_colab.sh").read_text()
    assert "TAG=${TAG:-}" in script
    assert 'OUT_TAG="${OUT_TAG}${TAG}"' in script


def test_run_enhance_covers_e1_e2_e3():
    """批次脚本必须真的包含三组实验，且 E1-C 要能优雅跳过（无 Drive / 无权重）。"""
    script = (REPO_ROOT / "scripts" / "colab" / "run_enhance.sh").read_text()
    for token in ["E1-A", "E1-B", "E1-C", "E3 plain+schema", "E3 cot_first+无schema", "E2 重复#1", "E2 重复#2"]:
        assert token in script, token
    assert "has_drive" in script and "跳过 E1-C" in script
    assert "TAG=_musttool" in script and "TAG=_e3" in script and "TAG=_rep1" in script


def test_runtime_tool_parses_specs_and_operations():
    """scripts/colab/runtime.py 的纯函数：规格解析与 Operation 结论（不联网）。"""
    import importlib.util

    spec_path = REPO_ROOT / "scripts" / "colab" / "runtime.py"
    spec = importlib.util.spec_from_file_location("colab_runtime", spec_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod.parse_spec("A100/STANDARD") == {
        "variant": "VARIANT_GPU",
        "accelerator": "A100",
        "shape": "SHAPE_STANDARD",
    }
    assert mod.parse_spec("t4/highmem")["shape"] == "SHAPE_HIGHMEM"
    assert mod.parse_spec("CPU")["variant"] == "VARIANT_CPU"
    assert mod.parse_spec("")["accelerator"] == "A100"

    # NO_RUNTIMES：这才是「开不到卡」的真话，MCP 只会回 Precondition check failed
    assert "NO_RUNTIMES" in mod.describe_operation(
        {
            "done": True,
            "error": {
                "code": 9,
                "message": "assignWithRetry: context deadline exceeded",
                "details": [{"reason": "NO_RUNTIMES"}],
            },
        }
    )
    ok = mod.describe_operation({"done": True, "response": {"name": "runtimes/x"}})
    assert ok.startswith("成功") and "runtimes/x" in ok
    assert mod.describe_operation({"done": False}) == "运行中"
