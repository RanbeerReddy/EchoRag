"""End-to-end smoke test of the full pipeline in offline mock mode."""

import json

from echo_rag.config import load_config
from echo_rag.experiments.runner import run_all_experiments


def test_full_pipeline_smoke_mock(tmp_path):
    cfg = load_config(profile="smoke", mock=True, out_dir=str(tmp_path / "smoke_out"))
    cfg.n_stream = 40
    cfg.n_q = 20
    cfg.gen_eval_n = 6
    cfg.boot = 50
    res = run_all_experiments(cfg)

    out = tmp_path / "smoke_out"
    assert (out / "manifest.json").exists()
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["mock"] is True
    assert manifest["profile"] == "smoke"

    expected_results = [
        "e0_prop1_mc.csv",
        "e0_prop2_flip.csv",
        "e0_echosim_main.csv",
        "e1_raw.csv",
        "e1_significance.csv",
        "e5_heldout.csv",
        "e5_dependence_quality.csv",
        "e6_ablations.csv",
        "e7_ir.csv",
        "e8_generation.csv",
        "e9_overhead.csv",
        "e10_natural_audit.csv",
    ]
    for name in expected_results:
        assert (out / "results" / name).exists(), f"Missing result: {name}"

    expected_tables = [
        "echosim_main.tex",
        "main_acc.tex",
        "main_ECE.tex",
        "main_AURC.tex",
        "significance.tex",
        "heldout.tex",
        "ablations.tex",
        "ir.tex",
        "generation.tex",
    ]
    for name in expected_tables:
        assert (out / "tables" / name).exists(), f"Missing table: {name}"

    expected_figs = [
        "fig_accuracy_vs_echo.png",
        "fig_risk_coverage_reliability.png",
        "fig_ir_budget.png",
        "fig_keff.png",
    ]
    for name in expected_figs:
        assert (out / "figures" / name).exists(), f"Missing figure: {name}"

    assert not res["raw"].empty
