from pathlib import Path


def test_repository_ignores_jupyter_checkpoint_directories():
    project_dir = Path(__file__).resolve().parents[1]
    ignore_patterns = {
        line.strip()
        for line in (project_dir / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }

    assert ".ipynb_checkpoints/" in ignore_patterns


def test_fresh_launcher_forces_new_attention_graph_and_training_artifacts():
    project_dir = Path(__file__).resolve().parents[1]
    script = (project_dir / "run_fresh_ragtruth_train_test.sh").read_text(
        encoding="utf-8"
    )

    assert "set -euo pipefail" in script
    assert "FRESH_RUN_ID" in script
    assert "date -u" in script
    assert "GIT_REV" in script
    assert "BASHPID" in script
    assert 'FRESH_RUN_ID="${GIT_REV}_${UTC_STAMP}_p${BASHPID}"' in script
    assert 'ATTENTION_CACHE_TAG="fresh_attention_${FRESH_RUN_ID}"' in script
    assert 'EXTRACTION_TAG="fresh_hypergraphs_${FRESH_RUN_ID}"' in script
    assert 'RUN_TAG="fresh_unsupervised_${FRESH_RUN_ID}_seed42"' in script
    assert "export ATTENTION_CACHE_TAG EXTRACTION_TAG RUN_TAG" in script
    assert "export RESUME_EXTRACTION=0" in script
    assert (
        "unset ATTENTION_CACHE_ROOT HG_ROOT RUN_ROOT LOG_ROOT METRICS_PATH REPORT_PATH"
        in script
    )
    assert 'exec bash "$SCRIPT_DIR/run_ragtruth_train_test.sh"' in script
    assert "git pull" not in script


def test_remote_first_run_uses_the_fresh_end_to_end_launcher():
    project_dir = Path(__file__).resolve().parents[1]
    instructions = (project_dir / "REMOTE_RUN_RAGTRUTH.md").read_text(
        encoding="utf-8"
    )

    fail_fast = instructions.index("set -euo pipefail")
    pull = instructions.index("git pull --ff-only origin main")
    launch = instructions.index("nohup bash ./run_fresh_ragtruth_train_test.sh")

    assert fail_fast < pull < launch
    assert (
        'LOG_FILE="$(mktemp "$PWD/run_full_unsupervised_'
        '$(date -u +%Y%m%dT%H%M%SZ)_XXXXXXXX.log")"'
        in instructions
    )
    assert '> "$LOG_FILE" 2>&1 &' in instructions
    assert "FOLLOW: tail -n 200 -F" in instructions
    assert "> run_full_unsupervised.log" not in instructions


def test_pipeline_builds_train_and_test_graphs_before_training_detector():
    project_dir = Path(__file__).resolve().parents[1]
    script = (project_dir / "run_ragtruth_train_test.sh").read_text(encoding="utf-8")

    train_graphs = script.index("build_and_validate_split train")
    test_graphs = script.index("build_and_validate_split test")
    detector_training = script.index("train_unsupervised_hypergraph.py")

    assert train_graphs < test_graphs < detector_training
    assert "validate_ragtruth_hypergraphs.py" in script
    assert "--generator-model llama-2-7b-chat" in script
    assert "--task-type all" in script
    assert "/data/RAGTruth/dataset" in script
    assert "/models/Meta-Llama-3.1-8B-Instruct" in script
    assert "--max-samples" not in script
    assert "/smoke" not in script
    assert "MAX_LENGTH" not in script
    assert "--max-length" not in script
    assert "--system-prompt" not in script
    assert "--fail-fast" not in script
    assert "full_context" in script
    assert "all layers, all heads, full context, no truncation" in script
    assert "--attention-cache-dir \"$ATTENTION_CACHE_ROOT/$split\"" in script
    assert "--attention-cache-dtype \"$ATTENTION_CACHE_DTYPE\"" in script
    assert "--attention-cache-floor \"$ATTENTION_CACHE_FLOOR\"" in script
    assert "$SCRIPT_DIR/outputs/attention_cache/" in script
    assert "--attention-layer" not in script
    assert "--top-k \"$HYPEREDGE_TOP_K\"" not in script
    assert "--contamination 0.10" in script
    assert "--incidence-swap-ratio 0.25" in script
    assert "--node-quantile 0.99" in script
    assert "--response-quantile 0.95" in script
    assert "--node-mask-ratio" not in script
    assert "--hyperedge-mask-ratio" not in script


def test_formal_pipeline_does_not_require_torch_geometric():
    project_dir = Path(__file__).resolve().parents[1]
    script = (project_dir / "run_ragtruth_train_test.sh").read_text(encoding="utf-8")
    requirements = (project_dir / "requirements-ragtruth.txt").read_text(
        encoding="utf-8"
    )

    assert "torch_geometric" not in script
    assert "torch-geometric" not in requirements


def test_pipeline_defaults_to_fresh_artifacts_and_validated_explicit_resume():
    project_dir = Path(__file__).resolve().parents[1]
    script = (project_dir / "run_ragtruth_train_test.sh").read_text(encoding="utf-8")

    assert "set -euo pipefail" in script
    assert "git status --porcelain --untracked-files=normal" in script
    assert "--overwrite" not in script
    assert 'CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"' in script
    assert "--attn-implementation eager" in script
    assert "--attn-implementation sdpa" not in script
    assert 'RESUME_EXTRACTION="${RESUME_EXTRACTION:-0}"' in script
    assert "resume_args+=(--resume-existing)" in script
    assert "Fresh extraction refused" in script
    assert "Do not reuse the old 450-file cache" in script
    assert 'GIT_REV="$(git rev-parse --short=12 HEAD)"' in script
    assert "layer14" not in script
    assert "layer24" not in script


def test_pipeline_evaluates_predictions_after_detector_training():
    project_dir = Path(__file__).resolve().parents[1]
    script = (project_dir / "run_ragtruth_train_test.sh").read_text(encoding="utf-8")

    detector_training = script.index("train_unsupervised_hypergraph.py")
    evaluation = script.index("evaluate_unsupervised_predictions.py")

    assert detector_training < evaluation
    assert '--graph-dir "$HG_ROOT/test"' in script
    assert '--predictions "$RUN_ROOT/predictions.jsonl"' in script
    assert '--output "$METRICS_PATH"' in script
    assert '--report-output "$REPORT_PATH"' in script
    assert 'REPORT_PATH="${REPORT_PATH:-$RUN_ROOT/evaluation_report.txt}"' in script
    assert 'cat "$REPORT_PATH"' in script
