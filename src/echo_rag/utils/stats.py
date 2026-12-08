"""Calibration, selective prediction, and paired significance metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar


def llr_vec(r: np.ndarray, K: int) -> np.ndarray:
    """Log-likelihood ratio vote strength log(r * (K - 1) / (1 - r))."""
    r_clip = np.clip(np.asarray(r, dtype=float), 0.02, 0.98)
    K_eff = max(2, int(K))
    return np.log(r_clip * (K_eff - 1.0) / (1.0 - r_clip))


def logit(p: np.ndarray | float) -> np.ndarray | float:
    p_clip = np.clip(p, 1e-3, 1.0 - 1e-3)
    return np.log(p_clip / (1.0 - p_clip))


def softmax1(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    z = z - np.max(z)
    e = np.exp(z)
    return e / np.sum(e)


def softmax_batch(Z: np.ndarray) -> np.ndarray:
    Z = np.asarray(Z, dtype=float)
    Z = Z - np.max(Z, axis=1, keepdims=True)
    e = np.exp(Z)
    return e / np.sum(e, axis=1, keepdims=True)


def conf_correct(coll: list[dict[str, Any] | None], T: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute top-1 posterior confidence and binary correctness across fused questions.

    Includes a 0.0 reference logit for the unseen (+1) claim so single-claim clusters
    yield calibrated confidence proportional to effective support rather than 1.0.
    """
    conf = np.zeros(len(coll), dtype=float)
    cor = np.zeros(len(coll), dtype=float)
    for n, entry in enumerate(coll):
        if entry is None:
            continue
        pr = softmax1(np.append(T * entry["z"], 0.0))[:-1]
        j = int(np.argmax(pr))
        conf[n] = float(pr[j])
        cor[n] = float(entry["ok"][j])
    return conf, cor


def fit_T(coll: list[dict[str, Any] | None]) -> float:
    """Fit positive temperature T minimizing top-1 calibration BCE on validation data."""

    def objective(log_T: float) -> float:
        T = float(np.exp(log_T))
        conf, cor = conf_correct(coll, T)
        return float(-np.mean(cor * np.log(conf + 1e-9) + (1.0 - cor) * np.log(1.0 - conf + 1e-9)))

    # Coarse grid search followed by local Brent refinement to avoid local flat spots.
    grid = np.linspace(np.log(0.03), np.log(16.0), 40)
    vals = [objective(g) for g in grid]
    best_idx = int(np.argmin(vals))
    lo = grid[max(0, best_idx - 2)]
    hi = grid[min(len(grid) - 1, best_idx + 2)]
    res = minimize_scalar(objective, bounds=(float(lo), float(hi)), method="bounded")
    return float(np.exp(res.x))


def ece_score(conf: np.ndarray, cor: np.ndarray, bins: int = 10) -> float:
    """Expected Calibration Error with uniform bins in (0, 1]."""
    e = 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            e += float(m.mean()) * abs(float(cor[m].mean()) - float(conf[m].mean()))
    return float(e)


def brier_score(conf: np.ndarray, cor: np.ndarray) -> float:
    return float(np.mean((conf - cor) ** 2))


def risk_cov(conf: np.ndarray, cor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (coverage, risk) sorted from highest to lowest confidence."""
    order = np.argsort(-conf, kind="stable")
    c = cor[order]
    n = np.arange(1, len(c) + 1)
    return n / len(c), 1.0 - np.cumsum(c) / n


def metrics_from(conf: np.ndarray, cor: np.ndarray) -> dict[str, float]:
    """Compute accuracy, calibration (ECE, BCE, Brier), and selective QA (AURC, acc@80%)."""
    cov, risk = risk_cov(conf, cor)
    idx80 = max(0, int(0.8 * len(risk)) - 1)
    idx50 = max(0, int(0.5 * len(risk)) - 1)
    bce = float(-np.mean(cor * np.log(conf + 1e-9) + (1.0 - cor) * np.log(1.0 - conf + 1e-9)))
    return dict(
        acc=float(cor.mean()),
        ECE=ece_score(conf, cor),
        BCE=bce,
        Brier=brier_score(conf, cor),
        AURC=float(risk.mean()),
        acc80=float(1.0 - risk[idx80]),
        acc50=float(1.0 - risk[idx50]),
    )


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    """Two-sided paired bootstrap test of mean(a - b) with 95% CI."""
    rng = np.random.default_rng(seed)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    n = len(d)
    if n == 0:
        return dict(diff=0.0, lo=0.0, hi=0.0, p=1.0)
    idx = rng.integers(0, n, size=(n_boot, n))
    bs = d[idx].mean(axis=1)
    p = float(min(1.0, 2.0 * min((bs <= 0).mean(), (bs >= 0).mean())))
    return dict(
        diff=float(d.mean()),
        lo=float(np.percentile(bs, 2.5)),
        hi=float(np.percentile(bs, 97.5)),
        p=p,
    )
