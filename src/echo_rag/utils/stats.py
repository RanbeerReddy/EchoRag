"""Calibration, selective prediction, CIG, retrieval metrics, and valid cluster-level statistics."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest, norm as scipy_norm, wilcoxon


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


def entry_probs(entry: dict[str, Any], T: float) -> np.ndarray:
    """Return posterior probability vector over observed claims for a fused entry.

    Supports both single-logit entries (`z`) and marginalized-provenance mixture entries
    (`z_samples`: shape (S, C)) where Bayesian model averaging averages post-softmax
    distributions rather than plugging expected weights into softmax.
    """
    if "z_samples" in entry and entry["z_samples"] is not None:
        Z = np.asarray(entry["z_samples"], dtype=float)  # (S, C)
        S = Z.shape[0]
        if S == 0:
            return softmax1(np.append(T * entry["z"], 0.0))[:-1]
        zeros = np.zeros((S, 1), dtype=float)
        P = softmax_batch(np.hstack([T * Z, zeros]))[:, :-1]
        return P.mean(axis=0)
    return softmax1(np.append(T * entry["z"], 0.0))[:-1]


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
        pr = entry_probs(entry, T)
        j = int(np.argmax(pr))
        conf[n] = float(pr[j])
        cor[n] = float(entry["ok"][j])
    return conf, cor


def conf_correct_uncertainty(
    coll: list[dict[str, Any] | None],
    T: float,
    beta: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (selection_score, posterior_conf, correctness) incorporating provenance std if present."""
    conf = np.zeros(len(coll), dtype=float)
    cor = np.zeros(len(coll), dtype=float)
    unc = np.zeros(len(coll), dtype=float)
    for n, entry in enumerate(coll):
        if entry is None:
            continue
        if "z_samples" in entry and entry["z_samples"] is not None and len(entry["z_samples"]) > 1:
            Z = np.asarray(entry["z_samples"], dtype=float)
            P = softmax_batch(np.hstack([T * Z, np.zeros((Z.shape[0], 1))]))[:, :-1]
            pr = P.mean(axis=0)
            j = int(np.argmax(pr))
            conf[n] = float(pr[j])
            unc[n] = float(P[:, j].std())
            cor[n] = float(entry["ok"][j])
        else:
            pr = entry_probs(entry, T)
            j = int(np.argmax(pr))
            conf[n] = float(pr[j])
            cor[n] = float(entry["ok"][j])
    sel_score = np.clip(conf - beta * unc, 0.0, 1.0)
    return sel_score, conf, cor


def fit_T(coll: list[dict[str, Any] | None]) -> float:
    """Fit positive temperature T minimizing top-1 calibration BCE on validation data."""

    def objective(log_T: float) -> float:
        T = float(np.exp(log_T))
        conf, cor = conf_correct(coll, T)
        return float(-np.mean(cor * np.log(conf + 1e-9) + (1.0 - cor) * np.log(1.0 - conf + 1e-9)))

    grid = np.linspace(np.log(0.03), np.log(16.0), 40)
    vals = [objective(g) for g in grid]
    best_idx = int(np.argmin(vals))
    lo = grid[max(0, best_idx - 2)]
    hi = grid[min(len(grid) - 1, best_idx + 2)]
    res = minimize_scalar(objective, bounds=(float(lo), float(hi)), method="bounded")
    return float(np.exp(res.x))


def ece_score(conf: np.ndarray, cor: np.ndarray, bins: int = 10) -> float:
    """Expected Calibration Error with uniform bins in (0, 1]."""
    conf = np.asarray(conf, dtype=float)
    cor = np.asarray(cor, dtype=float)
    if len(conf) == 0:
        return float("nan")
    e = 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            e += float(m.mean()) * abs(float(cor[m].mean()) - float(conf[m].mean()))
    return float(e)


def brier_score(conf: np.ndarray, cor: np.ndarray) -> float:
    conf = np.asarray(conf, dtype=float)
    cor = np.asarray(cor, dtype=float)
    return float(np.mean((conf - cor) ** 2)) if len(conf) else float("nan")


def binary_nll(conf: np.ndarray, cor: np.ndarray) -> float:
    conf = np.clip(np.asarray(conf, dtype=float), 1e-7, 1.0 - 1e-7)
    cor = np.asarray(cor, dtype=float)
    return float(-np.mean(cor * np.log(conf) + (1.0 - cor) * np.log(1.0 - conf))) if len(conf) else float("nan")


def risk_cov(conf: np.ndarray, cor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (coverage, risk) sorted from highest to lowest confidence."""
    conf = np.asarray(conf, dtype=float)
    cor = np.asarray(cor, dtype=float)
    if len(conf) == 0:
        return np.array([]), np.array([])
    order = np.argsort(-conf, kind="stable")
    c = cor[order]
    n = np.arange(1, len(c) + 1)
    return n / len(c), 1.0 - np.cumsum(c) / n


def aurc_score(conf: np.ndarray, cor: np.ndarray) -> float:
    _, risk = risk_cov(conf, cor)
    return float(risk.mean()) if len(risk) else float("nan")


def metrics_from(conf: np.ndarray, cor: np.ndarray) -> dict[str, float]:
    """Compute accuracy, calibration (ECE, BCE/NLL, Brier), and selective QA (AURC, acc@80%, acc@50%)."""
    conf = np.asarray(conf, dtype=float)
    cor = np.asarray(cor, dtype=float)
    cov, risk = risk_cov(conf, cor)
    idx80 = max(0, int(0.8 * len(risk)) - 1)
    idx50 = max(0, int(0.5 * len(risk)) - 1)
    bce = binary_nll(conf, cor)
    return dict(
        acc=float(cor.mean()),
        ECE=ece_score(conf, cor),
        BCE=bce,
        NLL=bce,
        Brier=brier_score(conf, cor),
        AURC=float(risk.mean()),
        acc80=float(1.0 - risk[idx80]),
        acc50=float(1.0 - risk[idx50]),
    )


def confidence_inflation_gap(
    conf_full: np.ndarray,
    conf_collapsed: np.ndarray,
    cor_full: np.ndarray | None = None,
    cor_collapsed: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute Confidence Inflation Gap (Rahadi 2026, Def. 3): conf(D_q) - conf(D_q^collapse).

    Reports both raw mean CIG, mean |CIG|, and wrong-only CIG (inflation specifically on errors).
    """
    diff = np.asarray(conf_full, dtype=float) - np.asarray(conf_collapsed, dtype=float)
    out = dict(
        CIG_mean=float(diff.mean()) if len(diff) else float("nan"),
        CIG_abs=float(np.abs(diff).mean()) if len(diff) else float("nan"),
        CIG_p95=float(np.percentile(diff, 95)) if len(diff) else float("nan"),
    )
    if cor_full is not None:
        wrong = np.asarray(cor_full, dtype=float) < 0.5
        out["CIG_on_wrong"] = float(diff[wrong].mean()) if wrong.any() else 0.0
    return out


def retrieval_metrics(
    origin_ids: np.ndarray,
    has_ans: np.ndarray,
    k: int,
    total_distinct_ans_origins: int | None = None,
) -> dict[str, float]:
    """Compute Recall@k, Precision@k, MRR@k, nDCG@k, and Distinct-Origin Coverage@k."""
    m = min(k, len(has_ans))
    if m == 0:
        return dict(recall_k=0.0, precision_k=0.0, mrr_k=0.0, ndcg_k=0.0, origin_cov_k=0.0, distinct_origins_k=0.0)
    rel = np.asarray(has_ans[:m], dtype=float)
    total_pos = float(np.sum(has_ans))
    prec = float(rel.mean())
    rec = float(rel.sum() / max(1.0, total_pos))
    hits = np.where(rel > 0.5)[0]
    mrr = float(1.0 / (hits[0] + 1)) if len(hits) else 0.0
    dcg = float(np.sum(rel / np.log2(np.arange(2, m + 2))))
    ideal = np.sort(np.asarray(has_ans, dtype=float))[::-1][:m]
    idcg = float(np.sum(ideal / np.log2(np.arange(2, m + 2))))
    ndcg = float(dcg / max(1e-9, idcg)) if idcg > 0 else 0.0
    distinct_all = len(set(np.asarray(origin_ids)[:m].tolist()))
    ans_origins = set(np.asarray(origin_ids)[:m][rel > 0.5].tolist())
    denom_o = total_distinct_ans_origins if total_distinct_ans_origins is not None else len(
        set(np.asarray(origin_ids)[np.asarray(has_ans) > 0.5].tolist())
    )
    origin_cov = float(len(ans_origins) / max(1, denom_o))
    return dict(
        recall_k=rec,
        precision_k=prec,
        mrr_k=mrr,
        ndcg_k=ndcg,
        origin_cov_k=origin_cov,
        distinct_origins_k=float(distinct_all),
    )


def aggregate_by_cluster(
    values: np.ndarray,
    cluster_ids: Sequence[str] | np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """Average repeated observations (e.g., seeds) sharing the same cluster/question ID."""
    vals = np.asarray(values, dtype=float)
    cids = list(cluster_ids)
    assert len(vals) == len(cids), "values and cluster_ids must have identical length"
    buckets: dict[str, list[float]] = {}
    for v, c in zip(vals, cids):
        buckets.setdefault(str(c), []).append(float(v))
    keys = list(buckets.keys())
    agg = np.array([float(np.mean(buckets[k])) for k in keys], dtype=float)
    return agg, keys


def cohens_dz(a: np.ndarray, b: np.ndarray) -> float:
    """Paired Cohen's d_z effect size = mean(a - b) / std(a - b, ddof=1)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if len(d) < 2:
        return 0.0
    sd = float(np.std(d, ddof=1))
    return float(d.mean() / sd) if sd > 1e-12 else 0.0


def paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Two-sided Wilcoxon signed-rank test on paired cluster-level values."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    nz = d[np.abs(d) > 1e-12]
    if len(nz) < 1:
        return dict(stat=0.0, p=1.0, n_nonzero=0)
    try:
        res = wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
        return dict(stat=float(res.statistic), p=float(res.pvalue), n_nonzero=int(len(nz)))
    except ValueError:
        return dict(stat=0.0, p=1.0, n_nonzero=int(len(nz)))


def mcnemar_exact(a_bin: np.ndarray, b_bin: np.ndarray) -> dict[str, float]:
    """Exact binomial McNemar test on paired binary correctness vectors."""
    a = np.asarray(a_bin, dtype=bool)
    b = np.asarray(b_bin, dtype=bool)
    b_only = int(np.sum(~a & b))  # b correct, a wrong
    a_only = int(np.sum(a & ~b))  # a correct, b wrong
    n_disc = a_only + b_only
    if n_disc == 0:
        return dict(a_only=0, b_only=0, n_disc=0, p=1.0)
    res = binomtest(a_only, n_disc, 0.5, alternative="two-sided")
    return dict(a_only=a_only, b_only=b_only, n_disc=n_disc, p=float(res.pvalue))


def binary_mde(
    n: int,
    p_discordant: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> float:
    """Approximate two-sided minimum detectable paired accuracy difference (McNemar normal approx)."""
    if n <= 0 or p_discordant <= 0.0:
        return float("nan")
    z_a = float(scipy_norm.ppf(1.0 - alpha / 2.0))
    z_b = float(scipy_norm.ppf(power))
    return float((z_a + z_b) * math.sqrt(p_discordant / n))


def cluster_paired_bootstrap(
    a: np.ndarray,
    b: np.ndarray,
    cluster_ids: Sequence[str] | np.ndarray,
    n_boot: int = 5000,
    seed: int = 2026,
) -> dict[str, float]:
    """Valid paired cluster bootstrap resampling by independent unit (question/event ID).

    Repeated seeds sharing the same cluster_id are averaged first so N equals the number
    of independent questions/events (eliminating pseudoreplication).
    """
    a_agg, keys_a = aggregate_by_cluster(a, cluster_ids)
    b_agg, keys_b = aggregate_by_cluster(b, cluster_ids)
    assert keys_a == keys_b
    d = a_agg - b_agg
    n = len(d)
    if n == 0:
        return dict(diff=0.0, lo=0.0, hi=0.0, p=1.0, n_clusters=0, dz=0.0, p_wilcox=1.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bs = d[idx].mean(axis=1)
    # Plus-one smoothed two-sided bootstrap p-value avoids exact 0.0 claims
    p_pos = (float(np.sum(bs <= 0.0)) + 1.0) / (n_boot + 1.0)
    p_neg = (float(np.sum(bs >= 0.0)) + 1.0) / (n_boot + 1.0)
    p = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    wil = paired_wilcoxon(a_agg, b_agg)
    return dict(
        diff=float(d.mean()),
        lo=float(np.percentile(bs, 2.5)),
        hi=float(np.percentile(bs, 97.5)),
        p=p,
        n_clusters=n,
        dz=cohens_dz(a_agg, b_agg),
        p_wilcox=wil["p"],
    )


def cluster_metric_bootstrap(
    conf: np.ndarray,
    cor: np.ndarray,
    cluster_ids: Sequence[str] | np.ndarray,
    metric_fn,
    n_boot: int = 2000,
    seed: int = 2026,
    conf_b: np.ndarray | None = None,
    cor_b: np.ndarray | None = None,
) -> dict[str, float]:
    """Paired cluster bootstrap for non-additive set metrics such as AURC, ECE, or Brier.

    Resamples unique question/event IDs WITH all associated seeds kept together in each draw.
    """
    cids = np.asarray([str(x) for x in cluster_ids])
    uniq = np.unique(cids)
    groups = [np.where(cids == u)[0] for u in uniq]
    n = len(uniq)
    if n == 0:
        return dict(diff=0.0, lo=0.0, hi=0.0, p=1.0, n_clusters=0)
    conf = np.asarray(conf, dtype=float)
    cor = np.asarray(cor, dtype=float)
    obs_a = float(metric_fn(conf, cor))
    if conf_b is not None and cor_b is not None:
        conf_b = np.asarray(conf_b, dtype=float)
        cor_b = np.asarray(cor_b, dtype=float)
        obs = obs_a - float(metric_fn(conf_b, cor_b))
    else:
        obs = obs_a

    rng = np.random.default_rng(seed)
    bs = np.empty(n_boot, dtype=float)
    for b_i in range(n_boot):
        pick = rng.integers(0, n, size=n)
        idx = np.concatenate([groups[j] for j in pick])
        val_a = float(metric_fn(conf[idx], cor[idx]))
        if conf_b is not None and cor_b is not None:
            bs[b_i] = val_a - float(metric_fn(conf_b[idx], cor_b[idx]))
        else:
            bs[b_i] = val_a

    if conf_b is not None and cor_b is not None:
        p_pos = (float(np.sum(bs <= 0.0)) + 1.0) / (n_boot + 1.0)
        p_neg = (float(np.sum(bs >= 0.0)) + 1.0) / (n_boot + 1.0)
        p = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    else:
        p = float("nan")
    return dict(
        diff=obs,
        lo=float(np.percentile(bs, 2.5)),
        hi=float(np.percentile(bs, 97.5)),
        p=p,
        n_clusters=n,
    )


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Holm–Bonferroni step-down adjusted p-values (preserving input order)."""
    m = len(p_values)
    if m == 0:
        return []
    ps = np.asarray(p_values, dtype=float)
    order = np.argsort(ps)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * ps[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return [float(x) for x in adj]


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    """Legacy elementwise paired bootstrap (only valid when elements are independent units).

    For multi-seed experiments, use `cluster_paired_bootstrap` instead.
    """
    n = len(a)
    return cluster_paired_bootstrap(a, b, [str(i) for i in range(n)], n_boot=n_boot, seed=seed)
