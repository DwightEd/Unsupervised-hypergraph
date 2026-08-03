from pathlib import Path


def test_attribute_graph_script_compares_no_graph_and_graph_with_late_labels():
    root = Path(__file__).resolve().parents[1]
    content = (root / "run_attribute_graph_pilot.sh").read_text(encoding="utf-8")

    prepare = content.index("-m attribute_graph prepare")
    fit = content.index("-m attribute_graph fit")
    score = content.index("-m attribute_graph score")
    evaluate = content.index("-m attribute_graph evaluate")
    assert prepare < fit < score < evaluate
    assert "evaluation_labels" not in content[fit:score]
    assert 'for variant in attention_only attribute_graph' in content
    assert 'PILOT_DIR/frozen_input' in content


def test_attribute_graph_config_has_only_pilot_and_mixture_controls():
    root = Path(__file__).resolve().parents[1]
    content = (root / "configs/attribute_graph/pilot.env").read_text(
        encoding="utf-8"
    )

    for name in (
        "TAU",
        "SPLIT_SEED",
        "SEED",
        "VALIDATION_FRACTION",
        "TEST_FRACTION",
        "GMM_N_INIT",
        "GMM_REG_COVAR",
        "RESPONSE_TEMPERATURE",
    ):
        assert f'{name}="${{{name}:-' in content
    assert "EPOCHS" not in content
    assert "CONTAMINATION" not in content
