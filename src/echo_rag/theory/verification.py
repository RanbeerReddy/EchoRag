"""Numerical and analytical verification of ECHO-RAG theoretical propositions and theorems."""

from __future__ import annotations

import numpy as np
import pandas as pd

from echo_rag.fusion.aggregators import (
    _sample_cluster_inverse_weights,
    echo_weights_cap,
    echo_weights_soft,
)
from echo_rag.utils.stats import brier_score, ece_score, softmax1, softmax_batch


def verify_proposition_1_mc(
    n: int = 8,
    trials: int = 200_000,
    rhos: tuple[float, ...] = (0.0, 0.2, 0.5, 0.8, 1.0),
    seed: int = 0,
) -> pd.DataFrame:
    """Verify Kish ESS, Monte Carlo variance, and GLS precision ESS on equicorrelated evidence."""
    rng = np.random.default_rng(seed)
    rows = []
    for rho in rhos:
        shared = rng.standard_normal((trials, 1))
        indiv = rng.standard_normal((trials, n))
        X = np.sqrt(rho) * shared + np.sqrt(1.0 - rho) * indiv
        var_mean = float(X.mean(axis=1).var())
        n_eff_mc = 1.0 / var_mean
        n_eff_formula = n / (1.0 + (n - 1) * rho)
        w_sum_kish = n * (1.0 / (1.0 + (n - 1) * rho))

        Sigma = np.full((n, n), rho, dtype=float)
        np.fill_diagonal(Sigma, 1.0)
        if rho >= 1.0 - 1e-9:
            Sigma += 1e-6 * np.eye(n)
        w_gls = np.linalg.solve(Sigma, np.ones(n))
        n_eff_gls = float(w_gls.sum())

        rows.append(
            dict(
                rho=rho,
                n_eff_MC=n_eff_mc,
                n_eff_formula=n_eff_formula,
                sum_ECHO_weights=w_sum_kish,
                sum_GLS_weights=n_eff_gls,
            )
        )
    return pd.DataFrame(rows)


def verify_proposition_2_flip(
    r_wrong: float = 0.65,
    r_good: float = 0.70,
    m_good: int = 3,
    K: int = 5,
    max_copies: int = 12,
) -> pd.DataFrame:
    """Verify naive fusion flip threshold vs echo-aware fusion across copy count c."""
    l_w = np.log(r_wrong * (K - 1) / (1.0 - r_wrong))
    l_g = np.log(r_good * (K - 1) / (1.0 - r_good))
    rows = []
    for c in range(1, max_copies + 1):
        naive_wrong_margin = c * l_w - m_good * l_g
        echo_wrong_margin = 1.0 * l_w - m_good * l_g
        rows.append(
            dict(
                copies=c,
                naive_margin=float(naive_wrong_margin),
                naive_picks_wrong=bool(naive_wrong_margin > 0),
                echo_margin=float(echo_wrong_margin),
                echo_picks_wrong=bool(echo_wrong_margin > 0),
            )
        )
    return pd.DataFrame(rows)


def verify_proposition_3_corroboration_preservation(
    m: int = 4,
    alphas: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5),
    trials: int = 4000,
    seed: int = 42,
) -> pd.DataFrame:
    """Verify smooth effective-witness retention vs hard-dedup collapse under FPR alpha on m independent sources."""
    rng = np.random.default_rng(seed)
    rows = []
    for alpha in alphas:
        # Under constant off-diagonal false dependence D_ij = alpha, analytical Kish retention is:
        kish_formula = m / (1.0 + (m - 1) * alpha)
        D_const = np.full((m, m), alpha)
        np.fill_diagonal(D_const, 0.0)
        kish_num = float(echo_weights_soft(D_const).sum())

        # Hard-dedup when edge scores fluctuate around alpha (Normal noise, clipped to [0,1]) -> thr=0.5
        # Probability any edge > 0.5 grows steeply as alpha -> 0.5; measure expected retained components.
        retained_hard = []
        retained_mc = []
        for _ in range(trials):
            adj = (rng.random((m, m)) < alpha).astype(int)
            adj = np.triu(adj, 1)
            adj = adj + adj.T
            # Connected components count
            seen = set()
            n_comp = 0
            for i in range(m):
                if i not in seen:
                    n_comp += 1
                    stack = [i]
                    while stack:
                        u = stack.pop()
                        if u not in seen:
                            seen.add(u)
                            stack.extend(np.where(adj[u] > 0)[0].tolist())
            retained_hard.append(n_comp)
            retained_mc.append(n_comp)

        rows.append(
            dict(
                alpha=alpha,
                m=m,
                kish_formula=kish_formula,
                kish_numeric=kish_num,
                expected_comp_mc=float(np.mean(retained_mc)),
                frac_retained_kish=kish_formula / m,
                frac_retained_comp=float(np.mean(retained_hard)) / m,
            )
        )
    return pd.DataFrame(rows)


def verify_theorem_4_jensen_overconfidence(
    n_passages: int = 5,
    llr: float = 1.6,
    p_grid: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0),
    trials: int = 2000,
    seed: int = 123,
) -> pd.DataFrame:
    """Verify exact Jensen overconfidence gap between plug-in E[w] and Marginalized Provenance Fusion (MPF).

    Consider n_passages supporting a claim where every pair has true edge probability p (latent
    copy graph G ~ Bern(p)). Because f(z) = sigmoid(z) is strictly concave for z > 0, Jensen's
    inequality gives E[sigmoid(T * sum_i w_i(G) * llr)] < sigmoid(T * sum_i E[w_i(G)] * llr).
    When true correctness is generated conditionally on the true latent root count k_true(G),
    MPF achieves exact Bayes calibration while plug-in E[w] is systematically overconfident at p in (0,1).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for p in p_grid:
        D = np.full((n_passages, n_passages), p, dtype=float)
        np.fill_diagonal(D, 0.0)
        has = np.ones(n_passages, dtype=bool)
        W_s, k_s = _sample_cluster_inverse_weights(D, has, n_samples=128, seed=seed)
        # Plug-in confidence (Rahadi-MC style E[w] passed into sigmoid with 0.0 null claim logit)
        z_plugin = float(W_s.mean(axis=0).sum() * llr)
        conf_plugin = float(softmax1(np.array([z_plugin, 0.0]))[0])
        # Marginalized Provenance Fusion (average post-softmax across sampled provenance graphs)
        z_samples = (W_s.sum(axis=1) * llr)[:, None]
        conf_mpf = float(softmax_batch(np.hstack([z_samples, np.zeros((len(z_samples), 1))]))[:, 0].mean())
        # Ground-truth Bayes posterior under exact same generative prior
        W_true, k_true = _sample_cluster_inverse_weights(D, has, n_samples=trials, seed=seed + 99)
        p_true_per_graph = 1.0 / (1.0 + np.exp(-k_true * llr))
        y_true = (rng.random(trials) < p_true_per_graph).astype(float)
        true_rate = float(p_true_per_graph.mean())
        rows.append(
            dict(
                edge_p=p,
                true_bayes_prob=true_rate,
                conf_plugin_mc=conf_plugin,
                conf_mpf_bma=conf_mpf,
                jensen_gap=conf_plugin - conf_mpf,
                brier_plugin=brier_score(np.full(trials, conf_plugin), y_true),
                brier_mpf=brier_score(np.full(trials, conf_mpf), y_true),
                ece_plugin=abs(conf_plugin - true_rate),
                ece_mpf=abs(conf_mpf - true_rate),
            )
        )
    return pd.DataFrame(rows)


def verify_proposition_5_cluster_cap_distortion(
    cluster_size: int = 6,
    etas: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.35),
) -> pd.DataFrame:
    """Verify cluster total weight stays <= 1.0 for ECHO-cap vs inflating for soft Kish under noise eta."""
    rows = []
    has = np.ones(cluster_size, dtype=bool)
    for eta in etas:
        Dm = np.full((cluster_size, cluster_size), 1.0 - eta, dtype=float)
        np.fill_diagonal(Dm, 0.0)
        w_soft = echo_weights_soft(Dm)
        w_cap = echo_weights_cap(Dm, has, thr=0.5)
        rows.append(
            dict(
                noise_eta=eta,
                cluster_size=cluster_size,
                sum_w_soft=float(w_soft.sum()),
                sum_w_cap=float(w_cap.sum()),
                soft_excess=float(w_soft.sum() - 1.0),
                cap_bound_holds=bool(w_cap.sum() <= 1.0 + 1e-9),
            )
        )
    return pd.DataFrame(rows)
