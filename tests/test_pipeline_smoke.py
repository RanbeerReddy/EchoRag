"""End-to-end smoke test of the full v2 pipeline in offline mock mode."""

import json

from echo_rag.config import load_config
from echo_rag.experiments.runner import run_all_experiments


def test_full_pipeline_smoke_mock(tmp_path):
    cfg = load_config(profile="smoke_v2", mock=True, out_dir=str(tmp_path / "smoke_out"))
    cfg.n_stream = 45
    cfg.n_q = 24
    cfg.gen_eval_n = 6
    cfg.boot = 80
    cfg.mpf_samples = 12
    res = run_all_experiments(cfg)

    out = tmp_path / "smoke_out"
    assert (out / "manifest.json").exists()
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["mock"] is True
    assert manifest["split_audit"]["overlap_tr_va"] == 0
    assert manifest["split_audit"]["overlap_tr_te"] == 0
    assert manifest["split_audit"]["overlap_va_te"] == 0
    assert (out / "checkpoints" / "config_frozen.json").exists()
    assert (out / "checkpoints" / "models.pkl").exists()

    expected_results = [
        "e0_prop1_mc.csv",
        "e0_prop2_flip.csv",
        "e0_prop3_preservation.csv",
        "e0_thm4_jensen_gap.csv",
        "e0_prop5_cap_distortion.csv",
        "e0_echosim_main.csv",
        "e1_raw.csv",
        "e1_retrieval_blindness.csv",
        "e1_significance.csv",
        "e5_heldout.csv",
        "e5_dependence_quality.csv",
        "e6_ablations.csv",
        "e6_sensitivity_val.csv",
        "e7_ir.csv",
        "e8_generation.csv",
        "e9_overhead.csv",
        "e9_scaling.csv",
        "e10_triviaqa_lex_audit.csv",
    ]
    for name in expected_results:
        assert (out / "results" / name).exists(), f"Missing result: {name}"

    expected_figs = [
        "fig_architecture.pdf",
        "fig_architecture.svg",
        "fig_provenance_dag.pdf",
        "fig_accuracy_vs_echo.png",
        "fig_cig_vs_echo.png",
        "fig_risk_coverage_reliability.png",
        "fig_forest_significance.png",
        "fig_jensen_gap.png",
        "fig_ir_budget.png",
        "fig_keff.png",
        "fig_runtime_scaling.png",
    ]
    for name in expected_figs:
        assert (out / "figures" / name).exists(), f"Missing figure: {name}"

    assert not res["raw"].empty
    assert "p_holm" in res["significance"].columns
