"""Tests for fusion aggregators, cluster-cap & GLS invariants, retrieval, and digest."""

import numpy as np

from echo_rag.fusion.aggregators import (
    clusters,
    echo_weights_cap,
    echo_weights_gls,
    echo_weights_soft,
    fuse,
)
from echo_rag.fusion.digest import build_prompts
from echo_rag.fusion.retrieval import select_passages


def _make_dummy_pool():
    # Passages 0..3 form a wrong echo cluster (claim 0); 4..5 are independent correct (claim 1)
    M = 6
    D = np.zeros((M, M), dtype=float)
    for i in range(4):
        for j in range(4):
            if i != j:
                D[i, j] = 0.85
    # Introduce slight off-diagonal noise between clusters
    D[0, 4] = D[4, 0] = 0.12
    F = np.zeros((M, M, 17), dtype=np.float32)
    F[..., 0] = D + np.eye(M, dtype=np.float32)
    return dict(
        qid="q0",
        question="Who won?",
        aliases=["alice"],
        texts=[f"Passage {i}" for i in range(M)],
        domain=[f"d{i}.com" for i in range(M)],
        origin=np.array([0, 0, 0, 0, 1, 2]),
        kind=["cf", "cf_copy", "cf_copy", "cf_copy", "natural", "natural"],
        rel=np.array([0.95, 0.94, 0.93, 0.92, 0.70, 0.65]),
        cid=np.array([0, 0, 0, 0, 1, 1]),
        claim_ok=np.array([False, True]),
        claim_surf=["Bob", "Alice"],
        conf=np.array([0.8, 0.8, 0.8, 0.8, 0.85, 0.85]),
        r=np.array([0.7, 0.7, 0.7, 0.7, 0.75, 0.75]),
        F=F,
        D=D,
        Y=np.zeros((M, M), dtype=np.float32),
    )


def test_cluster_cap_invariant():
    rng = np.random.default_rng(7)
    for _ in range(25):
        M = 10
        A = rng.uniform(0.0, 1.0, size=(M, M))
        Dm = 0.5 * (A + A.T)
        np.fill_diagonal(Dm, 0.0)
        has = rng.random(M) > 0.2
        if not has.any():
            has[0] = True
        Dm *= np.outer(has, has)
        w = echo_weights_cap(Dm, has, thr=0.5)
        lab = clusters(Dm, thr=0.5)
        for c in np.unique(lab[has]):
            mem = (lab == c) & has
            assert w[mem].sum() <= 1.0 + 1e-9


def test_gls_exact_cluster_and_non_psd_stability():
    # Exact 4-passage cluster + 2 singletons
    D = np.zeros((6, 6), dtype=float)
    D[:4, :4] = 1.0
    np.fill_diagonal(D, 0.0)
    has = np.ones(6, dtype=bool)
    w = echo_weights_gls(D, has, reg=0.15)
    assert np.allclose(w[:4], 0.25, atol=1e-6)
    assert np.allclose(w[4:], 1.0, atol=1e-6)

    # Indefinite noisy D should remain finite and bounded in [0, 1]
    rng = np.random.default_rng(3)
    B = rng.uniform(0.0, 1.0, size=(8, 8))
    D_noisy = 0.5 * (B + B.T)
    np.fill_diagonal(D_noisy, 0.0)
    w_noisy = echo_weights_gls(D_noisy, np.ones(8, dtype=bool), reg=0.15)
    assert np.all(np.isfinite(w_noisy))
    assert np.all((w_noisy >= 0.0) & (w_noisy <= 1.0))


def test_echo_overcomes_wrong_cluster_whereas_majority_fails():
    p = _make_dummy_pool()
    idx = np.arange(6)
    maj = fuse(p, idx, "majority")
    echo_cap = fuse(p, idx, "echo_cap")
    echo_gls = fuse(p, idx, "echo_gls")
    assert maj is not None and echo_cap is not None and echo_gls is not None
    # Majority picks Bob (claim 0, ok=False); ECHO variants pick Alice (claim 1, ok=True).
    assert not maj["ok"][int(np.argmax(maj["z"]))]
    assert echo_cap["ok"][int(np.argmax(echo_cap["z"]))]
    assert echo_gls["ok"][int(np.argmax(echo_gls["z"]))]
    assert echo_cap["k_hat"] < 3.5
    assert echo_weights_soft(p["D"]).sum() < 3.5


def test_ir_dpp_selects_independent_passages():
    p = _make_dummy_pool()
    # With budget B=4, topB picks [0, 1, 2, 3] (all wrong cluster); ir_dpp should include 4 or 5.
    top_b = select_passages(p, B=4, how="topB")
    dpp_b = select_passages(p, B=4, how="ir_dpp", B0=2, tau=0.99)
    assert len(top_b) == 4 and len(set(dpp_b)) == 4
    assert (4 in dpp_b) or (5 in dpp_b)


def test_build_prompts_conditions():
    p = _make_dummy_pool()
    prompts = build_prompts(p, k=6, T_echo=1.0)
    assert {"vanilla", "vanilla_warn", "dedup", "echo", "echo_mpf"}.issubset(set(prompts.keys()))
    assert "independent sources~" in prompts["echo"]
    assert "k_eff=" in prompts["echo_mpf"]
    assert "Evidence digest:" not in prompts["vanilla_warn"]
    assert "NOT independent" in prompts["vanilla_warn"]
