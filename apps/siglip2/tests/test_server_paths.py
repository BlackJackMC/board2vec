"""Check imports in clean subprocesses instead of pytest's augmented sys.path."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

SERVICE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_DIR.parents[1]


@pytest.mark.parametrize("working_directory", ["repo", "service", "outside"])
@pytest.mark.parametrize("pipeline_path", [False, True])
def test_launcher_resolves_server_imports_from_any_directory(
    working_directory: str, pipeline_path: bool, tmp_path: Path
) -> None:
    directories = {"repo": REPO_ROOT, "service": SERVICE_DIR, "outside": tmp_path}
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    if pipeline_path:
        environment["PYTHONPATH"] = str(REPO_ROOT / "apps/inference_pipeline/src")
    completed = subprocess.run(
        [sys.executable, str(SERVICE_DIR / "scripts/run_server.py"), "--help"],
        cwd=directories[working_directory],
        env=environment,
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    assert "Run the SigLIP2 unary gRPC server" in completed.stdout
    assert "Loading SigLIP2 model" not in completed.stderr
