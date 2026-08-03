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
    for command in (
        "prepare",
        "train",
        "fit-mixture",
        "score",
        "evaluate",
        "summarize",
    ):
        assert command in completed.stdout


def test_train_cli_exposes_hierarchical_ssl_and_queue_controls():
    project_root = Path(__file__).resolve().parents[2]
    completed = subprocess.run(
        [sys.executable, "-m", "hypergraph_ssl", "train", "--help"],
        cwd=project_root,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    for option in (
        "--covariance-weight",
        "--local-global-weight",
        "--local-global-temperature",
        "--variance-queue-size",
        "--aggregation-chunk-size",
    ):
        assert option in completed.stdout
