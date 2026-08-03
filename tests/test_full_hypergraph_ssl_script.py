from pathlib import Path


def test_full_script_prepares_once_runs_multiseed_ablations_and_summarizes():
    project_root = Path(__file__).resolve().parents[1]
    content = (project_root / "run_full_hypergraph_ssl.sh").read_text(encoding="utf-8")

    assert content.count("-m hypergraph_ssl prepare") == 1
    assert "SEEDS" in content
    for variant in (
        "main",
        "no_message_passing",
        "no_local_global",
        "no_noncollapse",
    ):
        assert variant in content
    assert "-m hypergraph_ssl summarize" in content
    assert "evaluation_labels.jsonl" in content
    assert "RESUME" in content
