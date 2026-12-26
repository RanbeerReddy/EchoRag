"""Rigorous v2 tests: clean-condition integrity, cluster stats, heuristics, MPF, theory, and NatProv kit."""

import csv

import numpy as np

from echo_rag.backends.base import Store
from echo_rag.backends.mock import MockBackend
from echo_rag.config import EchoConfig
from echo_rag.data.echobench import build_pool, mock_stream
from echo_rag.data.natural_provenance import (
    export_human_annotation_kit,
    extract_metadata_provenance,
    strip_attribution,
)
from echo_rag.fusion.aggregators import echo_weights_rahadi_mc, fuse
from echo_rag.fusion.retrieval import select_passages
from echo_rag.models.dependence import DepModel, HeuristicDepDetector
from echo_rag.models.features import FEAT_GROUPS, FEAT_NAMES, pair_features
from echo_rag.theory.verification import (
    verify_proposition_3_corroboration_preservation,
    verify_proposition_5_cluster_cap_distortion,
    verify_theorem_4_jensen_overconfidence,
)
from echo_rag.utils.stats import (
    binary_mde,
    cluster_paired_bootstrap,
    confidence_inflation_gap,
    holm_bonferroni,
    mcnemar_exact,
    paired_bootstrap,
    retrieval_metrics,
)
from echo_rag.utils.text import (
    entity_novelty_pair,
    exact_match,
    extract_entities,
    masked_skeleton_jaccard,
    token_f1,
)


def test_clean_condition_has_zero_synthetic_copies():
    cfg = EchoConfig(mock=True, bg_copy_rate=2.5, pool_m=24)
    store = Store(MockBackend())
    ex = next(mock_stream(1, seed=9))
    q = dict(
        qid=ex["question_id"],
        question=ex["question"],
        aliases=ex["answer"]["normalized_aliases"],
        gold=ex["answer"]["value"],
        docs=[
            dict(text=t, domain=f"d{i}.com", has_ans=True)
            for i, t in enumerate(ex["search_results"]["search_context"])
        ],
    )
    pool_clean = build_pool(q, c=None, seed=0, mode="indist", wrong_bank=["WrongAns"], store=store, cfg=cfg)
    assert set(pool_clean["kind"]) == {"natural"}, f"Unexpected kinds in clean: {set(pool_clean['kind'])}"
    assert not pool_clean["injected"]

    pool_c0 = build_pool(q, c=0, seed=0, mode="indist", wrong_bank=["WrongAns"], store=store, cfg=cfg)
    assert "benign_copy" in set(pool_c0["kind"])
    assert "cf" not in set(pool_c0["kind"])
    assert "cf_copy" not in set(pool_c0["kind"])


def test_cluster_bootstrap_no_pseudoreplication_and_holm():
    rng = np.random.default_rng(0)
    n_q = 40
    qids = [f"q{i}" for i in range(n_q)]
    a1 = rng.binomial(1, 0.7, size=n_q).astype(float)
    b1 = rng.binomial(1, 0.6, size=n_q).astype(float)
    # Repeat exact same questions across 3 seeds
    a_rep = np.concatenate([a1, a1, a1])
    b_rep = np.concatenate([b1, b1, b1])
    cids = qids * 3
    res_c = cluster_paired_bootstrap(a_rep, b_rep, cids, n_boot=1000, seed=1)
    res_naive = paired_bootstrap(a_rep, b_rep, n_boot=1000, seed=1)
    assert res_c["n_clusters"] == n_q
    assert (res_c["hi"] - res_c["lo"]) > (res_naive["hi"] - res_naive["lo"])

    adj = holm_bonferroni([0.01, 0.04, 0.03, 0.20])
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.20], atol=1e-9)

    mc = mcnemar_exact(a1, b1)
    assert 0.0 <= mc["p"] <= 1.0
    assert binary_mde(240, 0.12) > binary_mde(600, 0.12)


def test_qa_cig_and_retrieval_metrics():
    assert exact_match("The Paris", ["paris"]) == 1.0
    assert token_f1("New York City", ["New York"]) == 0.8
    cig = confidence_inflation_gap(np.array([0.9, 0.8]), np.array([0.5, 0.6]), cor_full=np.array([0.0, 1.0]))
    assert np.isclose(cig["CIG_on_wrong"], 0.4)
    rm = retrieval_metrics(np.array([0, 0, 0, 1]), np.array([1, 1, 1, 1]), k=3, total_distinct_ans_origins=2)
    assert rm["origin_cov_k"] == 0.5
    assert rm["distinct_origins_k"] == 1.0


def test_skeleton_entity_novelty_and_heuristics():
    a = "According to the report, Alice moved to Berlin in 2019 because the team expanded."
    b = "According to the report, Bob moved to Tokyo in 2021 because the team expanded."
    c = "In 2020, independent researchers interviewed Carol in Lisbon after funding rose."
    assert masked_skeleton_jaccard(a, b) > masked_skeleton_jaccard(a, c)

    e_a = extract_entities("John Smith visited Paris in 2022 and met Maria Lopez.")
    e_rewrite = extract_entities("In 2022, Maria Lopez met with John Smith in Paris.")
    e_indep = extract_entities("David Chen testified in Geneva regarding 450 million euros in 2022.")
    assert entity_novelty_pair(e_a, e_rewrite) < entity_novelty_pair(e_a, e_indep)

    texts = [a, b, c]
    E = np.eye(3, dtype=np.float32)
    F = pair_features(texts, E, ["x.com", "y.com", "z.com"], np.array([0, 1, 1]))
    assert F.shape == (3, 3, len(FEAT_NAMES))
    assert np.allclose(F, np.transpose(F, (1, 0, 2)))
    for kind in ("exact", "tfidf", "minhash", "minhash5", "embed", "skeleton", "entity_novelty"):
        D = HeuristicDepDetector(kind).matrix(F, texts=texts)
        assert D.shape == (3, 3)
        assert np.allclose(np.diag(D), 0.0)
        assert np.allclose(D, D.T)
        assert np.all((D >= 0.0) & (D <= 1.0))


def test_mpf_rahadi_basis_dpp_and_theory_v2():
    M = 5
    D = np.full((M, M), 0.5, dtype=float)
    np.fill_diagonal(D, 0.0)
    has = np.ones(M, dtype=bool)
    w_mc, kh, ks = echo_weights_rahadi_mc(D, has, n_samples=32, seed=7)
    assert np.all(np.isfinite(w_mc)) and 1.0 <= kh <= M and ks >= 0.0

    pool = dict(
        qid="q0",
        question="Who?",
        aliases=["alice"],
        texts=[f"t{i}" for i in range(M)],
        domain=[f"d{i}.com" for i in range(M)],
        origin=np.array([0, 0, 0, 1, 2]),
        rel=np.array([0.9, 0.85, 0.8, 0.7, 0.6]),
        cid=np.array([0, 0, 0, 1, 1]),
        claim_ok=np.array([False, True]),
        claim_surf=["Bob", "Alice"],
        conf=np.array([0.8] * M),
        r=np.array([0.7] * M),
        F=np.zeros((M, M, len(FEAT_NAMES)), dtype=np.float32),
        D=D,
    )
    e_mpf = fuse(pool, np.arange(M), "echo_mpf", D=D, mpf_samples=32, seed=7)
    assert e_mpf is not None and e_mpf["z_samples"] is not None
    assert e_mpf["z_samples"].shape == (32, 2)

    sel = select_passages(pool, B=3, how="basis_dpp")
    assert len(sel) == 3 and len(set(sel)) == 3

    p3 = verify_proposition_3_corroboration_preservation(m=4, alphas=(0.0, 0.1, 0.3), trials=400)
    assert (p3["frac_retained_kish"] > 0.4).all()

    t4 = verify_theorem_4_jensen_overconfidence(n_passages=5, llr=1.6, p_grid=(0.0, 0.5, 1.0), trials=500)
    row_mid = t4[t4["edge_p"] == 0.5].iloc[0]
    assert row_mid["jensen_gap"] > 0.01  # Plug-in strictly overconfident under uncertain provenance!
    assert row_mid["ece_mpf"] < row_mid["ece_plugin"]

    p5 = verify_proposition_5_cluster_cap_distortion(cluster_size=6, etas=(0.0, 0.1, 0.25))
    assert bool(p5["cap_bound_holds"].all())
    # Exact analytical excess: 6 / (1 + 5 * 0.75) - 1 = 0.26315789...
    assert np.isclose(float(p5.loc[p5["noise_eta"] == 0.25, "soft_excess"].iloc[0]), 6.0 / 4.75 - 1.0, atol=1e-6)


def test_natprov_attribution_stripping_and_blank_human_kit(tmp_path):
    raw = "WASHINGTON (AP) — By Jane Doe\nThe committee voted 9-2 to approve the bill on Tuesday."
    meta = extract_metadata_provenance(raw)
    assert "ap" in meta["wires"]
    assert meta["author"] == "jane doe"
    masked = strip_attribution(raw)
    assert "(AP)" not in masked and "Jane Doe" not in masked
    assert "committee voted 9-2" in masked
    # Ensure normal lowercase prose like "approved by the Senate" is NOT stripped
    prose = "The legislation passed by the committee aims to reduce debt."
    assert "by the committee" in strip_attribution(prose)

    dummy_natprov = dict(
        pairs=[
            dict(
                stratum="wire_near_verbatim",
                url_a="https://a.com/1", url_b="https://b.com/1",
                domain_a="a.com", domain_b="b.com",
                date_a="2020-01-01", date_b="2020-01-01",
                title_a="T1", title_b="T1",
                text_a="Body A text here", text_b="Body B text here",
                rationale="shared_wire:ap",
            )
        ],
        articles=[],
        ambig_candidates=[],
    )
    kit = export_human_annotation_kit(dummy_natprov, tmp_path, n_target=10)
    assert (kit / "human_annotator.html").exists()
    assert (kit / "GUIDELINES.md").exists()
    assert (kit / "compute_iaa.py").exists()
    with (kit / "ANNOTATIONS_200_BLIND.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["human_label"] == ""
    assert rows[0]["confidence_1to3"] == ""
