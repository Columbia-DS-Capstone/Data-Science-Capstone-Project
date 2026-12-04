"""Check the user's demo command without starting a pipeline or accessing Vertex."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.mark.parametrize("dataset", ["default", "bank_marketing", "polish", "ieee_cis"])
def test_shared_runner_passes_dataset_and_loads_env_without_running_demo(tmp_path, dataset):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy(SCRIPTS / "run_e2e.sh", scripts)
    (tmp_path / ".env").write_text(
        "GOOGLE_CLOUD_PROJECT=offline-test\nGOOGLE_CLOUD_LOCATION=global\nVERTEX_MODEL=offline\n"
        "LANGSMITH_TRACING=true\n"
    )
    uv = tmp_path / "uv"
    uv.write_text(
        '#!/bin/sh\nset -e\ntest "$LANGSMITH_TRACING" = true\n'
        'test "$LANGSMITH_HIDE_INPUTS" = true\ntest "$LANGSMITH_HIDE_OUTPUTS" = true\n'
        'printf "%s\\n" "$@"\n'
    )
    uv.chmod(0o755)
    result = subprocess.run(
        ["bash", str(scripts / "run_e2e.sh"), dataset],
        env={**os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"]},
        capture_output=True, text=True, check=True,
    )
    assert result.stdout.splitlines() == [
        "run", "--frozen", "python", "-u", "-m", "agentic_gan.orchestrator", "--dataset", dataset
    ]


@pytest.mark.parametrize("args", [[], ["unknown"], ["default", "extra"]])
def test_shared_runner_rejects_invalid_arguments_before_loading_env(args):
    result = subprocess.run(
        ["bash", str(SCRIPTS / "run_e2e.sh"), *args], capture_output=True, text=True
    )
    assert result.returncode == 2
