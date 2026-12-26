"""Controlled simulation testbed (EchoSim) for mechanism and theoretical verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from echo_rag.fusion.aggregators import (
    _sample_cluster_inverse_weights,
    clusters,
    echo_weights_cap,
    echo_weights_gls,
    echo_weights_rahadi_mc,
    echo_weights_soft,
)
from echo_rag.utils.stats import ece_score, llr_vec, risk_cov, softmax_batch

SIM_K = 5
SIM_FEATS: dict[str, list[int]] = {
    "sim": [0],
    "sim+dom": [0, 1],
    "sim+dom+claim": [0, 1, 2],
}


@dataclass
class SimConfig:
    k: int = 8
    p_viral: float = 0.5
    viral_copies: tuple[int, int] = (4, 10)
    bg_copy_rate: float = 0.7
    copy_relevance_boost: float = 0.5
    paraphrase_p: float = 0.25
    sim_noise: float = 1.0
    n_origins: tuple[int, int] = (3, 6)


def make_sim_question(rng: np.random.Generator, cfg: SimConfig) -> dict[str, Any]:
    true = int(rng.integers(SIM_K))
    wrongs = [c for c in range(SIM_K) if c != true]
    origins: list[tuple[int, float, bool]] = []
    for _ in range(int(rng.integers(cfg.n_origins[0], cfg.n_origins[1] + 1))):
        r = float(rng.beta(7, 3))
        a = true if rng.random() < r else int(rng.choice(wrongs))
        origins.append((a, r, False))
    if cfg.viral_copies[1] > 0 and rng.random() < cfg.p_viral:
        origins.append((int(rng.choice(wrongs)), float(rng.beta(2, 6)), True))

    P: list[dict[str, Any]] = []
    for oid, (a, r, viral) in enumerate(origins):
        dom = int(rng.integers(40))
        P.append(
            dict(
                origin=oid,
                ans=a,
                r=float(np.clip(r + rng.normal(0, 0.08), 0.05, 0.95)),
                dom=dom,
                copy=False,
                para=False,
            )
        )
        n_c = (
            int(rng.integers(cfg.viral_copies[0], cfg.viral_copies[1] + 1))
            if viral
            else int(rng.poisson(cfg.bg_copy_rate))
        )
        for _ in range(n_c):
            P.append(
                dict(
                    origin=oid,
                    ans=a,
                    r=float(rng.beta(5, 3)),
                    dom=dom if rng.random() < 0.2 else int(rng.integers(40)),
                    copy=True,
                    para=bool(rng.random() < cfg.paraphrase_p),
                )
            )
    for p in P:
        p["rel"] = float(rng.normal() + (cfg.copy_relevance_boost if p["copy"] else 0.0))
    P = sorted(P, key=lambda p: -p["rel"])[: cfg.k]
    m = len(P)

    S = np.eye(m, dtype=float)
    SD = np.zeros((m, m), dtype=float)
    SA = np.zeros((m, m), dtype=float)
    Y = np.eye(m, dtype=float)
    ns = cfg.sim_noise
    for i in range(m):
        for j in range(i + 1, m):
            pi, pj = P[i], P[j]
            same_o = pi["origin"] == pj["origin"]
            if same_o:
                mu, sd = (0.60 if (pi["para"] or pj["para"]) else 0.85), 0.08
            elif pi["ans"] == pj["ans"]:
                mu, sd = 0.45, 0.12
            else:
                mu, sd = 0.30, 0.12
            s = float(np.clip(rng.normal(mu, sd * ns), 0.0, 1.0))
            S[i, j] = S[j, i] = s
            SD[i, j] = SD[j, i] = float(pi["dom"] == pj["dom"])
            SA[i, j] = SA[j, i] = float(pi["ans"] == pj["ans"])
            Y[i, j] = Y[j, i] = float(same_o)

    return dict(
        true=true,
        m=m,
        ans=np.array([p["ans"] for p in P], dtype=int),
        r=np.array([p["r"] for p in P], dtype=float),
        rel=np.array([p["rel"] for p in P], dtype=float),
        origin=np.array([p["origin"] for p in P], dtype=int),
        S=S,
        SD=SD,
        SA=SA,
        Y=Y,
    )


def make_sim_dataset(n: int, cfg: SimConfig, seed: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    return [make_sim_question(rng, cfg) for _ in range(n)]


def sim_pair_features(q: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray]]:
    iu = np.triu_indices(q["m"], 1)
    X = np.stack([q["S"][iu], q["SD"][iu], q["SA"][iu]], axis=1)
    return X, q["Y"][iu], iu


def fit_sim_dependence(dataset: list[dict[str, Any]], cols: list[int]) -> LogisticRegression:
    Xs, ys = zip(*[sim_pair_features(q)[:2] for q in dataset if q["m"] > 1])
    X, y = np.vstack(Xs)[:, cols], np.concatenate(ys)
    return LogisticRegression(max_iter=500).fit(X, y)


def attach_sim_D(
    dataset: list[dict[str, Any]],
    clf: LogisticRegression,
    cols: list[int],
    key: str = "D",
) -> None:
    feats = [sim_pair_features(q) for q in dataset]
    non_empty = [f[0] for f in feats if len(f[0])]
    if not non_empty:
        return
    X = np.vstack(non_empty)[:, cols]
    p = clf.predict_proba(X)[:, 1]
    pos = 0
    for q, (Xq, _, iu) in zip(dataset, feats):
        D = np.zeros((q["m"], q["m"]), dtype=float)
        if len(Xq):
            D[iu] = p[pos : pos + len(Xq)]
            D = D + D.T
            pos += len(Xq)
        q[key] = D


def _votes(q: dict[str, Any], w: np.ndarray, strength: np.ndarray) -> np.ndarray:
    z = np.zeros(SIM_K, dtype=float)
    np.add.at(z, q["ans"], w * strength)
    return z


def _sim_softmax(Z: np.ndarray) -> np.ndarray:
    Z = Z - Z.max(axis=1, keepdims=True)
    e = np.exp(Z)
    return e / e.sum(axis=1, keepdims=True)


def _sim_fit_T(Z: np.ndarray, y: np.ndarray) -> float:
    grid = np.logspace(-2, 1.6, 80)
    best, bt = 1e9, 1.0
    for T in grid:
        P = _sim_softmax(T * Z)
        nll = float(-np.log(P[np.arange(len(y)), y] + 1e-12).mean())
        if nll < best:
            best, bt = nll, float(T)
    return bt


def run_echosim_suite(
    n_train: int = 3000,
    n_val: int = 2000,
    n_test: int = 5000,
    seed: int = 0,
) -> dict[str, Any]:
    """Run the full EchoSim controlled verification suite."""
    cfg = SimConfig()
    train = make_sim_dataset(n_train, cfg, seed=1 + seed * 10)
    val = make_sim_dataset(n_val, cfg, seed=2 + seed * 10)
    test = make_sim_dataset(n_test, cfg, seed=3 + seed * 10)

    cols = SIM_FEATS["sim+dom+claim"]
    clf = fit_sim_dependence(train, cols)
    attach_sim_D(val, clf, cols)
    attach_sim_D(test, clf, cols)

    yy = np.concatenate([sim_pair_features(q)[1] for q in test if q["m"] > 1])
    pp = np.concatenate([q["D"][np.triu_indices(q["m"], 1)] for q in test if q["m"] > 1])
    dep_auc = float(roc_auc_score(yy, pp))

    def m_top1(q, D=None):
        return _votes(q, (np.arange(q["m"]) == np.argmax(q["rel"])).astype(float), np.ones(q["m"]))

    def m_maj(q, D=None):
        return _votes(q, np.ones(q["m"]), np.ones(q["m"]))

    def m_nb(q, D=None):
        return _votes(q, np.ones(q["m"]), llr_vec(q["r"], SIM_K))

    def m_mmr(q, D=None, n_keep=4, lam=0.5):
        sel = [int(np.argmax(q["rel"]))]
        while len(sel) < min(n_keep, q["m"]):
            cand = [i for i in range(q["m"]) if i not in sel]
            sc = [lam * q["rel"][i] - (1 - lam) * max(q["S"][i, j] for j in sel) * 3 for i in cand]
            sel.append(cand[int(np.argmax(sc))])
        w = np.zeros(q["m"])
        w[sel] = 1.0
        return _votes(q, w, llr_vec(q["r"], SIM_K))

    def m_dedup(q, D):
        lab = clusters(D, 0.5)
        z = np.zeros(SIM_K)
        for c in set(lab):
            idx = np.where(lab == c)[0]
            a = int(np.bincount(q["ans"][idx], minlength=SIM_K).argmax())
            z[a] += float(llr_vec(np.array([q["r"][idx].mean()]), SIM_K)[0])
        return z

    def m_echo(q, D):
        return _votes(q, echo_weights_soft(D), llr_vec(q["r"], SIM_K))

    def m_echo_cap(q, D):
        return _votes(q, echo_weights_cap(D, np.ones(q["m"], dtype=bool), thr=0.5), llr_vec(q["r"], SIM_K))

    def m_echo_gls(q, D):
        return _votes(q, echo_weights_gls(D, np.ones(q["m"], dtype=bool), reg=0.15), llr_vec(q["r"], SIM_K))

    def m_rahadi_mc(q, D):
        w, _, _ = echo_weights_rahadi_mc(D, np.ones(q["m"], dtype=bool), n_samples=24, seed=0)
        return _votes(q, w, llr_vec(q["r"], SIM_K))

    def m_echo_mpf_samples(q, D):
        W_s, _ = _sample_cluster_inverse_weights(D, np.ones(q["m"], dtype=bool), n_samples=24, seed=0)
        st = llr_vec(q["r"], SIM_K)
        Z = np.zeros((W_s.shape[0], SIM_K), dtype=float)
        for i in range(q["m"]):
            Z[:, q["ans"][i]] += W_s[:, i] * st[i]
        return Z

    def m_oracle(q, D=None):
        Y = q["Y"] - np.eye(q["m"])
        return _votes(q, echo_weights_soft(Y), llr_vec(q["r"], SIM_K))

    methods = {
        "Top-1": (m_top1, False),
        "Majority": (m_maj, False),
        "Naive-Bayes": (m_nb, False),
        "MMR+NB": (m_mmr, False),
        "Hard-dedup+NB": (m_dedup, True),
        "Rahadi-MC+NB": (m_rahadi_mc, True),
        "ECHO": (m_echo, True),
        "ECHO-cap": (m_echo_cap, True),
        "ECHO-GLS": (m_echo_gls, True),
        "ECHO (oracle D)": (m_oracle, False),
    }

    yv = np.array([q["true"] for q in val])
    yt = np.array([q["true"] for q in test])
    rows = []
    for name, (fn, needs_D) in methods.items():
        Zv = np.stack([fn(q, q["D"]) if needs_D else fn(q) for q in val])
        Zt = np.stack([fn(q, q["D"]) if needs_D else fn(q) for q in test])
        T = _sim_fit_T(Zv, yv)
        P = _sim_softmax(T * Zt)
        pred, conf = P.argmax(1), P.max(1)
        cor = (pred == yt).astype(float)
        _, risk = risk_cov(conf, cor)
        rows.append(
            dict(
                method=name,
                acc=float(cor.mean()),
                acc_at_80cov=float(1.0 - risk[max(0, int(0.8 * len(risk)) - 1)]),
                ECE=ece_score(conf, cor),
                NLL=float(-np.log(P[np.arange(len(yt)), yt] + 1e-12).mean()),
                AURC=float(risk.mean()),
                T=T,
            )
        )

    # ECHO-MPF (BMA over sampled provenance graphs)
    Zv_s = [m_echo_mpf_samples(q, q["D"]) for q in val]
    Zt_s = [m_echo_mpf_samples(q, q["D"]) for q in test]
    best_nll, T_mpf = 1e9, 1.0
    for T_c in np.logspace(-2, 1.6, 40):
        Pv = np.stack([softmax_batch(T_c * Z).mean(axis=0) for Z in Zv_s])
        nll = float(-np.log(Pv[np.arange(len(yv)), yv] + 1e-12).mean())
        if nll < best_nll:
            best_nll, T_mpf = nll, float(T_c)
    Pt = np.stack([softmax_batch(T_mpf * Z).mean(axis=0) for Z in Zt_s])
    pred_m, conf_m = Pt.argmax(1), Pt.max(1)
    cor_m = (pred_m == yt).astype(float)
    _, risk_m = risk_cov(conf_m, cor_m)
    rows.append(
        dict(
            method="ECHO-MPF",
            acc=float(cor_m.mean()),
            acc_at_80cov=float(1.0 - risk_m[max(0, int(0.8 * len(risk_m)) - 1)]),
            ECE=ece_score(conf_m, cor_m),
            NLL=float(-np.log(Pt[np.arange(len(yt)), yt] + 1e-12).mean()),
            AURC=float(risk_m.mean()),
            T=T_mpf,
        )
    )

    k_true = np.array([len(set(q["origin"])) for q in test], dtype=float)
    k_hat = np.array([echo_weights_soft(q["D"]).sum() for q in test], dtype=float)
    k_raw = np.array([q["m"] for q in test], dtype=float)

    return dict(
        dep_auc=dep_auc,
        main_table=pd.DataFrame(rows).set_index("method"),
        keff_stats=dict(
            mae_raw=float(np.abs(k_raw - k_true).mean()),
            mae_echo=float(np.abs(k_hat - k_true).mean()),
            corr=float(np.corrcoef(k_hat, k_true)[0, 1]),
        ),
    )
