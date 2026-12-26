"""Independence-seeking passage selection (ECHO-IR, ECHO-DPP, and approximate BasisDPP-RAG)."""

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
    d = np.sqrt(np.clip(np.diag(K), 1e-8, None))
    K = K / np.outer(d, d)
    np.fill_diagonal(K, 1.0)
    return K


def _basis_dpp_kernel(
    D: np.ndarray,
    rel_z: np.ndarray,
    cid: np.ndarray,
    gamma: float = 0.6,
    claim_bonus: float = 0.25,
    reg: float = 0.15,
) -> np.ndarray:
    """Approximate factorized quality-aware BasisDPP-RAG kernel L = diag(q) S_basis diag(q).

    NOTE: Approximate implementation inspired by BasisDPP-RAG (OpenReview id=abw1AA4w6X);
    separates query relevance (q) from evidence-basis similarity (approximated via our learned
    dependence matrix D, lightly preserving distinct-basis claim diversity). Not an exact
    reproduction of the authors' full model since the OpenReview API was access-restricted.
    """
    S_dep = _psd_kernel(D, reg=reg)
    M = D.shape[0]
    # Mildly encourage keeping distinct-origin passages even when they agree on the same claim
    # by shrinking off-diagonal correlation slightly when D is low and claim matches.
    same_claim = (cid[:, None] >= 0) & (cid[:, None] == cid[None, :])
    np.fill_diagonal(same_claim, False)
    indep_agree = same_claim & (D < 0.35)
    S_basis = S_dep.copy()
    S_basis[indep_agree] *= (1.0 - claim_bonus)
    vals, vecs = np.linalg.eigh(S_basis)
    vals = np.clip(vals, reg, None)
    S_psd = (vecs * vals) @ vecs.T
    q = np.exp(np.clip(gamma * rel_z, -3.0, 3.0))
    return (q[:, None] * S_psd) * q[None, :]


def select_passages(
    p: dict[str, Any],
    B: int,
    how: str,
    B0: int | None = None,
    lam: float = 1.0,
    T: float = 1.0,
    tau: float = 0.9,
    reg: float = 0.15,
    d_key: str = "D",
) -> np.ndarray:
    """Select B passages from candidate pool under different diversity/independence criteria."""
    M = len(p["texts"])
    if B >= M or how == "topB":
        return np.arange(min(B, M))

    rel = np.asarray(p["rel"], dtype=float)
    rz = (rel - rel.mean()) / (rel.std() + 1e-9)
    D = np.asarray(p[d_key], dtype=float)
    cos = np.asarray(p["F"][..., 0], dtype=float)

    if how == "basis_dpp":
        # Greedy MAP inference for factorized DPP kernel L (log det marginal gain)
        L = _basis_dpp_kernel(D, rz, p["cid"], gamma=0.6, claim_bonus=0.25, reg=reg)
        S: list[int] = [int(np.argmax(np.diag(L)))]
        while len(S) < min(B, M):
            rest = [i for i in range(M) if i not in S]
            S_arr = np.array(S, dtype=int)
            L_SS = L[np.ix_(S_arr, S_arr)]
            sign_b, logdet_b = np.linalg.slogdet(L_SS + 1e-8 * np.eye(len(S_arr)))
            best_i, best_gain = rest[0], -1e18
            for i in rest:
                cand_arr = np.array(S + [i], dtype=int)
                _, logdet_c = np.linalg.slogdet(L[np.ix_(cand_arr, cand_arr)] + 1e-8 * np.eye(len(cand_arr)))
                gain = float(logdet_c - logdet_b) if sign_b > 0 else -1e18
                if gain > best_gain:
                    best_gain, best_i = gain, i
            S.append(best_i)
        return np.array(sorted(S), dtype=int)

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
    method: str = "echo_cap",
    lam: float = 1.0,
) -> tuple[dict[str, float], np.ndarray]:
    def run(pools: Sequence[dict[str, Any]], T: float) -> list[dict[str, Any] | None]:
        coll = []
        for p in pools:
            idx = select_passages(p, B, how, lam=lam, T=T)
            coll.append(fuse(p, idx, method, D=p["D"]))
        return coll

    T = fit_T(run(pv, 1.0))
    coll = run(pt, T)
    conf, cor = conf_correct(coll, T)
    return metrics_from(conf, cor), cor
