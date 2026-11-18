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
