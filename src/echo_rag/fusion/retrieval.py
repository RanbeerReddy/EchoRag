"""Independence-seeking passage selection (ECHO-IR and submodular ECHO-DPP)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from echo_rag.fusion.aggregators import fuse
from echo_rag.utils.stats import conf_correct, fit_T, metrics_from, softmax1


def _psd_kernel(D: np.ndarray, reg: float = 0.15) -> np.ndarray:
    """Build a strictly positive-definite correlation kernel Sigma from pairwise D."""
    M = D.shape[0]
    if M == 0:
        return np.zeros((0, 0), dtype=float)
    S_raw = D.astype(float).copy()
    np.fill_diagonal(S_raw, 1.0)
    vals, vecs = np.linalg.eigh(S_raw)
    vals_clipped = np.clip(vals, reg, None)
    K = (vecs * vals_clipped) @ vecs.T
    # Rescale diagonal to 1 so conditional variances lie in [0, 1].
    d = np.sqrt(np.clip(np.diag(K), 1e-8, None))
    K = K / np.outer(d, d)
    np.fill_diagonal(K, 1.0)
    return K


def select_passages(
    p: dict[str, Any],
    B: int,
    how: str,
    B0: int | None = None,
    lam: float = 1.0,
    T: float = 1.0,
    tau: float = 0.9,
    reg: float = 0.15,
) -> np.ndarray:
    """Select B passages from candidate pool under different diversity/independence criteria."""
    M = len(p["texts"])
    if B >= M or how == "topB":
        return np.arange(min(B, M))

    rel = np.asarray(p["rel"], dtype=float)
    rz = (rel - rel.mean()) / (rel.std() + 1e-9)
    D = np.asarray(p["D"], dtype=float)
    cos = np.asarray(p["F"][..., 0], dtype=float)

    B0_eff = B0 or max(2, B // 2)
    B0_eff = min(B0_eff, B, M)
    S = list(range(B0_eff))

    uncertain = True
    if how in ("ir", "ir_dpp"):
        e = fuse(p, np.array(S), "echo", D=D)
        if e is None or len(e["z"]) < 2 or e["k_hat"] < 1.5:
            uncertain = True
        else:
            pr = softmax1(np.append(T * e["z"], 0.0))[:-1]
            uncertain = float(pr.max()) < tau

    Sigma = _psd_kernel(D, reg=reg) if how == "ir_dpp" else None

    while len(S) < min(B, M):
        rest = [i for i in range(M) if i not in S]
        if how == "mmr_cos":
            sc = [float(rz[i]) - lam * 3.0 * max(float(cos[i, j]) for j in S) for i in rest]
        elif how == "mmr_dep":
            sc = [float(rz[i]) - lam * 3.0 * max(float(D[i, j]) for j in S) for i in rest]
        elif how == "ir":
            sc = [
                float(rz[i]) - (lam * 3.0 * max(float(D[i, j]) for j in S) if uncertain else 0.0)
                for i in rest
            ]
        elif how == "ir_dpp":
            if not uncertain or Sigma is None:
                sc = [float(rz[i]) for i in rest]
            else:
                S_arr = np.array(S, dtype=int)
                Sigma_SS = Sigma[np.ix_(S_arr, S_arr)]
                Sigma_SS_inv = np.linalg.inv(Sigma_SS)
                sc = []
                for i in rest:
                    k_iS = Sigma[i, S_arr]
                    cond_var = float(np.clip(Sigma[i, i] - k_iS @ Sigma_SS_inv @ k_iS, 0.0, 1.0))
                    # Schur-complement conditional variance measures remaining independent information.
                    sc.append(float(rz[i]) + lam * 3.0 * cond_var)
        else:
            raise ValueError(f"Unknown passage selector: {how}")
        S.append(rest[int(np.argmax(sc))])
    return np.array(sorted(S), dtype=int)


def eval_selection(
    pv: Sequence[dict[str, Any]],
    pt: Sequence[dict[str, Any]],
    B: int,
    how: str,
    method: str = "echo",
) -> tuple[dict[str, float], np.ndarray]:
    def run(pools: Sequence[dict[str, Any]], T: float) -> list[dict[str, Any] | None]:
        coll = []
        for p in pools:
            idx = select_passages(p, B, how, T=T)
            coll.append(fuse(p, idx, method, D=p["D"]))
        return coll

    T = fit_T(run(pv, 1.0))
    coll = run(pt, T)
    conf, cor = conf_correct(coll, T)
    return metrics_from(conf, cor), cor
