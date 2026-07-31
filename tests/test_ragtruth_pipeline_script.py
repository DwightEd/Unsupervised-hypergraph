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
    all_script = (project_dir / "run_ragtruth_train_test.sh").read_text(
        encoding="utf-8"
    )
    extract_script = (
        project_dir / "run_ragtruth_extract_validate.sh"
    ).read_text(encoding="utf-8")
    train_script = (
        project_dir / "run_ragtruth_train_evaluate.sh"
    ).read_text(encoding="utf-8")

    extraction_stage = all_script.index("run_ragtruth_extract_validate.sh")
    training_stage = all_script.index("run_ragtruth_train_evaluate.sh")
    assert extraction_stage < training_stage
    assert "get_response_attention.py" not in all_script
    assert "train_unsupervised_hypergraph.py" not in all_script

    train_graphs = extract_script.index("build_and_validate_split train")
    test_graphs = extract_script.index("build_and_validate_split test")
    assert train_graphs < test_graphs
    assert "validate_ragtruth_hypergraphs.py" in extract_script
    assert "--generator-model llama-2-7b-chat" in extract_script
    assert "--task-type all" in extract_script
    assert "/data/RAGTruth/dataset" in extract_script
    assert "/models/Meta-Llama-3.1-8B-Instruct" in extract_script
    assert "--max-samples" not in extract_script
    assert "/smoke" not in extract_script
    assert "MAX_LENGTH" not in extract_script
    assert "--max-length" not in extract_script
    assert "--system-prompt" not in extract_script
    assert "--fail-fast" not in extract_script
    assert "full_context" in extract_script
    assert "all layers, all heads, full context, no truncation" in extract_script
    assert "--attention-cache-dir \"$ATTENTION_CACHE_ROOT/$split\"" in extract_script
    assert "--attention-cache-dtype \"$ATTENTION_CACHE_DTYPE\"" in extract_script
    assert "--attention-cache-floor \"$ATTENTION_CACHE_FLOOR\"" in extract_script
    assert "$SCRIPT_DIR/outputs/attention_cache/" in extract_script
    assert "--attention-layer" not in extract_script
    assert "--top-k \"$HYPEREDGE_TOP_K\"" not in extract_script

    assert "train_unsupervised_hypergraph.py" in train_script
    assert "--contamination 0.10" in train_script
    assert "--incidence-swap-ratio 0.25" in train_script
    assert "--node-quantile 0.99" in train_script
    assert "--response-quantile 0.95" in train_script
    assert "--node-mask-ratio" not in train_script
    assert "--hyperedge-mask-ratio" not in train_script


def test_formal_pipeline_does_not_require_torch_geometric():
    project_dir = Path(__file__).resolve().parents[1]
    scripts = "\n".join(
        (project_dir / name).read_text(encoding="utf-8")
        for name in (
            "run_ragtruth_train_test.sh",
            "run_ragtruth_extract_validate.sh",
            "run_ragtruth_train_evaluate.sh",
        )
    )
    requirements = (project_dir / "requirements-ragtruth.txt").read_text(
        encoding="utf-8"
    )

    assert "torch_geometric" not in scripts
    assert "torch-geometric" not in requirements


def test_pipeline_defaults_to_fresh_artifacts_and_validated_explicit_resume():
    project_dir = Path(__file__).resolve().parents[1]
    script = (
        project_dir / "run_ragtruth_extract_validate.sh"
    ).read_text(encoding="utf-8")

    assert "set -euo pipefail" in script
    assert "git status --porcelain --untracked-files=normal" in script
    assert "--overwrite" not in script
    assert 'CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"' in script
    assert "--attn-implementation eager" in script
    assert "--attn-implementation sdpa" not in script
    assert 'RESUME_EXTRACTION="${RESUME_EXTRACTION:-0}"' in script
    assert "resume_args+=(--resume-existing)" in script
    assert "Fresh extraction refused" in script
    assert "Choose a new HG_ROOT or EXTRACTION_TAG" in script
    assert "Do not reuse the old 450-file cache" not in script
    assert 'GIT_REV="$(git rev-parse --short=12 HEAD)"' in script
    assert "layer14" not in script
    assert "layer24" not in script


def test_extraction_stage_accepts_an_explicit_cache_and_new_graph_root():
    project_dir = Path(__file__).resolve().parents[1]
    script = (
        project_dir / "run_ragtruth_extract_validate.sh"
    ).read_text(encoding="utf-8")

    assert 'ATTENTION_CACHE_ROOT="${ATTENTION_CACHE_ROOT:-' in script
    assert 'HG_ROOT="${HG_ROOT:-' in script
    assert 'for split_dir in "$HG_ROOT/train" "$HG_ROOT/test"' in script
    assert 'for split_dir in "$ATTENTION_CACHE_ROOT/train"' not in script
    assert "--attention-cache-dir \"$ATTENTION_CACHE_ROOT/$split\"" in script
    assert 'RESUME_EXTRACTION="${RESUME_EXTRACTION:-0}"' in script
    assert "resume_args+=(--resume-existing)" in script
    assert "train_unsupervised_hypergraph.py" not in script
    assert "evaluate_unsupervised_predictions.py" not in script


def test_training_stage_uses_validated_graphs_without_running_extraction():
    project_dir = Path(__file__).resolve().parents[1]
    script = (
        project_dir / "run_ragtruth_train_evaluate.sh"
    ).read_text(encoding="utf-8")

    assert "set -euo pipefail" in script
    assert 'HG_ROOT="${HG_ROOT:-' in script
    assert 'TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-4}"' in script
    assert (
        'MAX_BATCH_INCIDENCES="${MAX_BATCH_INCIDENCES:-1000000}"'
        in script
    )
    assert "train_unsupervised_hypergraph.py" in script
    assert '--batch-size "$TRAIN_BATCH_SIZE"' in script
    assert '--max-batch-incidences "$MAX_BATCH_INCIDENCES"' in script
    assert "evaluate_unsupervised_predictions.py" in script
    assert "get_response_attention.py" not in script
    assert "validate_ragtruth_hypergraphs.py" not in script


def test_remote_instructions_document_independent_cache_resume_and_training():
    project_dir = Path(__file__).resolve().parents[1]
    instructions = (project_dir / "REMOTE_RUN_RAGTRUTH.md").read_text(
        encoding="utf-8"
    )

    assert "bash ./run_ragtruth_extract_validate.sh" in instructions
    assert "bash ./run_ragtruth_train_evaluate.sh" in instructions
    assert "ATTENTION_CACHE_ROOT=" in instructions
    assert "HG_ROOT=" in instructions
    assert "RESUME_EXTRACTION=1" in instructions
    assert "TRAIN_BATCH_SIZE=4" in instructions
    assert "MAX_BATCH_INCIDENCES=1000000" in instructions


def test_pipeline_evaluates_predictions_after_detector_training():
    project_dir = Path(__file__).resolve().parents[1]
    script = (
        project_dir / "run_ragtruth_train_evaluate.sh"
    ).read_text(encoding="utf-8")

    detector_training = script.index("train_unsupervised_hypergraph.py")
    evaluation = script.index("evaluate_unsupervised_predictions.py")

    assert detector_training < evaluation
    assert '--graph-dir "$HG_ROOT/test"' in script
    assert '--predictions "$RUN_ROOT/predictions.jsonl"' in script
    assert '--output "$METRICS_PATH"' in script
    assert '--report-output "$REPORT_PATH"' in script
    assert 'REPORT_PATH="${REPORT_PATH:-$RUN_ROOT/evaluation_report.txt}"' in script
    assert 'cat "$REPORT_PATH"' in script
