from pathlib import Path


def test_partial_hypergraph_ssl_script_runs_label_separated_stages():
    project_root = Path(__file__).resolve().parents[1]
    content = (project_root / "run_partial_hypergraph_ssl.sh").read_text(
        encoding="utf-8"
    )

    stages = [
        "-m hypergraph_ssl prepare",
        "-m hypergraph_ssl train",
        "-m hypergraph_ssl fit-mixture",
        "-m hypergraph_ssl score",
        "-m hypergraph_ssl evaluate",
    ]
    positions = [content.index(stage) for stage in stages]
    assert positions == sorted(positions)
    train_block = content[positions[1] : positions[2]]
    assert "evaluation_labels" not in train_block
    assert '--message-passing-steps "$MESSAGE_PASSING_STEPS"' in train_block
    assert '--covariance-weight "$COVARIANCE_WEIGHT"' in train_block
    assert '--local-global-weight "$LOCAL_GLOBAL_WEIGHT"' in train_block
    assert '--local-global-temperature "$LOCAL_GLOBAL_TEMPERATURE"' in train_block
    assert '--variance-queue-size "$VARIANCE_QUEUE_SIZE"' in train_block
    assert '--aggregation-chunk-size "$AGGREGATION_CHUNK_SIZE"' in train_block
