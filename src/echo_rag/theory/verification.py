"""Numerical and analytical verification of ECHO-RAG theoretical propositions."""

from __future__ import annotations

import numpy as np
import pandas as pd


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

        # Exact GLS effective sample size 1^T Sigma^{-1} 1 (regularized slightly only at rho=1)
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
        # Under exact copy detection D_ij = 1 among copies, w_copy = 1/c -> total copy weight = 1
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
