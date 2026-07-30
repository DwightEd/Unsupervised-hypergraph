from pathlib import Path


def test_pipeline_builds_train_and_test_graphs_before_training_detector():
    project_dir = Path(__file__).resolve().parents[1]
    script = (project_dir / "run_ragtruth_train_test.sh").read_text(encoding="utf-8")

    train_graphs = script.index("--split train")
    test_graphs = script.index("--split test")
    detector_training = script.index("train_unsupervised_hypergraph.py")

    assert train_graphs < test_graphs < detector_training
    assert "--generator-model llama-2-7b-chat" in script
    assert "--task-type all" in script
    assert "/data/RAGTruth/dataset" in script
    assert "/models/Meta-Llama-3.1-8B-Instruct" in script
    assert "--max-samples" not in script
    assert "/smoke" not in script
    assert "MAX_LENGTH" not in script
    assert "--max-length" not in script
    assert "--system-prompt" not in script
    assert script.count("--fail-fast") == 2
    assert "full_context" in script
    assert "--contamination 0.10" in script
    assert "--incidence-swap-ratio 0.25" in script
    assert "--node-quantile 0.99" in script
    assert "--response-quantile 0.95" in script
    assert "--node-mask-ratio" not in script
    assert "--hyperedge-mask-ratio" not in script


def test_pipeline_is_resumable_and_stops_when_a_stage_fails():
    project_dir = Path(__file__).resolve().parents[1]
    script = (project_dir / "run_ragtruth_train_test.sh").read_text(encoding="utf-8")

    assert "set -euo pipefail" in script
    assert "--overwrite" not in script
    assert 'CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"' in script
    assert "--attn-implementation eager" in script
    assert "--attn-implementation sdpa" not in script
    assert 'ATTENTION_LAYER="${ATTENTION_LAYER:-14}"' in script
    assert "layer14" in script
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
