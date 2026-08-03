import subprocess
import sys
from pathlib import Path


def test_module_cli_exposes_label_separated_pipeline_commands():
    project_root = Path(__file__).resolve().parents[2]
    completed = subprocess.run(
        [sys.executable, "-m", "hypergraph_ssl", "--help"],
        cwd=project_root,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    for command in ("prepare", "train", "fit-mixture", "score", "evaluate"):
        assert command in completed.stdout
