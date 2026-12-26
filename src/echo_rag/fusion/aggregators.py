"""Claim fusion baselines, Rahadi-style MC discounting, and ECHO dependence-aware aggregators."""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Sequence

import numpy as np
from scipy.sparse.csgraph import connected_components

from echo_rag.utils.stats import (
    conf_correct,
    confidence_inflation_gap,
    fit_T,
    llr_vec,
    metrics_from,
)

METHODS: list[str] = [
    "Top-1",
    "Majority",
    "Naive-Bayes",
    "MMR+NB",
    "Exact-dedup+NB",
    "TFIDF-dedup+NB",
    "MinHash-dedup+NB",
    "Embed-dedup+NB",
    "Skeleton-dedup+NB",
    "EntityNov-dedup+NB",
    "Hard-dedup+NB",
    "Rahadi-MC+NB",
    "ECHO",
    "ECHO-cap",
    "ECHO-GLS",
    "ECHO-GLS-unc",
    "ECHO-MPF",
    "Hard-dedup (oracle D)",
    "ECHO (oracle D)",
    "ECHO-cap (oracle D)",
]

BASELINES: list[str] = [
    "Top-1",
    "Majority",
    "Naive-Bayes",
    "MMR+NB",
    "Exact-dedup+NB",
    "TFIDF-dedup+NB",
    "MinHash-dedup+NB",
    "Embed-dedup+NB",
    "Skeleton-dedup+NB",
    "EntityNov-dedup+NB",
    "Hard-dedup+NB",
    "Rahadi-MC+NB",
]

NON_LEARNED_DEDUP_BASELINES: list[str] = [
    "Exact-dedup+NB",
    "TFIDF-dedup+NB",
    "MinHash-dedup+NB",
    "Embed-dedup+NB",
    "Skeleton-dedup+NB",
    "EntityNov-dedup+NB",
]


def clusters(Dm: np.ndarray, thr: float = 0.5) -> np.ndarray:
    """Connected components over pairwise dependence matrix thresholded at thr."""
    _, lab = connected_components(Dm > thr, directed=False)
    return lab


def echo_weights_soft(Dm: np.ndarray) -> np.ndarray:
    """Kish-style effective weights w_i = 1 / (1 + sum_{j != i} D_ij)."""
    return 1.0 / (1.0 + Dm.sum(axis=1))


def echo_weights_cap(Dm: np.ndarray, has: np.ndarray, thr: float = 0.5) -> np.ndarray:
    """Cluster-capped effective weights ensuring every cluster contributes total weight <= 1."""
    soft = echo_weights_soft(Dm)
    lab = clusters(Dm, thr)
    if not has.any():
        return soft
    counts = np.bincount(lab[has], minlength=int(lab.max()) + 1)
    size = counts[lab]
    return np.minimum(soft, 1.0 / np.maximum(size, 1))


def echo_weights_gls(
    Dm: np.ndarray,
    has: np.ndarray,
    reg: float = 0.15,
    n_iter: int = 40,
    unc_alpha: float = 0.0,
) -> np.ndarray:
    """Box-constrained NN-GLS weights solving min_{w in [0,1]^M} 0.5 w^T Sigma_psd w - 1^T w.

    When unc_alpha > 0, adds edge-variance-scaled ridge reg + unc_alpha * mean_j(D_ij*(1-D_ij))
    on the diagonal so uncertain edges induce gentler precision inversion (`ECHO-GLS-unc`).
    """
    w = np.zeros(len(Dm), dtype=float)
    active = np.where(has)[0]
    if len(active) == 0:
        return w
    if len(active) == 1:
        w[active[0]] = 1.0
        return w

    D_sub = np.clip(Dm[np.ix_(active, active)].astype(float), 0.0, 1.0)
    S_raw = D_sub + np.eye(len(active), dtype=float)
    if unc_alpha > 0.0:
        edge_var = D_sub * (1.0 - D_sub)
        np.fill_diagonal(edge_var, 0.0)
        node_unc = edge_var.mean(axis=1)
        S_raw = S_raw + np.diag(unc_alpha * node_unc)
    vals, vecs = np.linalg.eigh(S_raw)
    vals_clipped = np.clip(vals, reg, None)
    S_psd = (vecs * vals_clipped) @ vecs.T
    L = float(vals_clipped.max())
    x = 1.0 / (1.0 + D_sub.sum(axis=1))
    ones = np.ones(len(active), dtype=float)
    for _ in range(n_iter):
        grad = S_psd @ x - ones
        x = np.clip(x - grad / L, 0.0, 1.0)
    w[active] = x
    return w


def _union_find_inv_sizes(n_a: int, u_edges: np.ndarray, v_edges: np.ndarray) -> tuple[list[float], int]:
    """Fast disjoint-set computation of (1/|C(i)| for each node, num_components)."""
    parent = list(range(n_a))
    size = [1] * n_a
    n_comp = n_a
    for u, v in zip(u_edges.tolist(), v_edges.tolist()):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        if u != v:
            if size[u] < size[v]:
                u, v = v, u
            parent[v] = u
            size[u] += size[v]
            n_comp -= 1
    inv = [0.0] * n_a
    for i in range(n_a):
        r = i
        while parent[r] != r:
            parent[r] = parent[parent[r]]
            r = parent[r]
        inv[i] = 1.0 / size[r]
    return inv, n_comp


def _sample_cluster_inverse_weights(
    Dm: np.ndarray,
    has: np.ndarray,
    n_samples: int = 32,
    seed: int = 0,
    eps: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample Bernoulli dependence graphs G^(s) ~ prod_{i<j} Bern(D_ij) and compute 1/|C_G(i)|.

    Uses a lightweight union-find implementation (~15x faster than scipy CSR conversion on k<=32).
    Returns (W_samples [S, M], k_eff_samples [S]).
    """
    M = len(Dm)
    active = np.where(has)[0]
    n_a = len(active)
    if n_a == 0:
        return np.zeros((1, M), dtype=float), np.zeros((1,), dtype=float)
    if n_a == 1:
        w = np.zeros((1, M), dtype=float)
        w[0, active[0]] = 1.0
        return w, np.ones((1,), dtype=float)

    D_sub = np.clip(Dm[np.ix_(active, active)].astype(float), 0.0, 1.0)
    iu0, iu1 = np.triu_indices(n_a, 1)
    probs = D_sub[iu0, iu1]

    # Deterministic fast path when all edges are effectively binary
    if not np.any((probs > eps) & (probs < 1.0 - eps)):
        edge = probs > 0.5
        inv, n_comp = _union_find_inv_sizes(n_a, iu0[edge], iu1[edge])
        w = np.zeros((1, M), dtype=float)
        w[0, active] = inv
        return w, np.array([float(n_comp)], dtype=float)

    rng = np.random.default_rng(seed)
    W = np.zeros((n_samples, M), dtype=float)
    k_s = np.empty(n_samples, dtype=float)
    draws = rng.random((n_samples, len(probs))) < probs[None, :]
    for s in range(n_samples):
        edge = draws[s]
        inv, n_comp = _union_find_inv_sizes(n_a, iu0[edge], iu1[edge])
        W[s, active] = inv
        k_s[s] = float(n_comp)
    return W, k_s


def echo_weights_rahadi_mc(
    Dm: np.ndarray,
    has: np.ndarray,
    n_samples: int = 32,
    seed: int = 0,
) -> tuple[np.ndarray, float, float]:
    """Rahadi (2026) approximate MC estimator w_i = E_G[1 / |C_G(i)|] (mean, k_eff_mean, k_eff_std)."""
    W, k_s = _sample_cluster_inverse_weights(Dm, has, n_samples=n_samples, seed=seed)
    return W.mean(axis=0), float(k_s.mean()), float(k_s.std())


def fuse(
    p: dict[str, Any],
    idx: Sequence[int] | np.ndarray,
    method: str,
    D: np.ndarray | None = None,
    r: np.ndarray | None = None,
    thr: float = 0.5,
    n_keep: int | None = None,
    reg: float = 0.15,
    mmr_lam: float = 0.5,
    mpf_samples: int = 32,
    seed: int = 0,
    unc_alpha: float = 0.5,
) -> dict[str, Any] | None:
    """Fuse claims over selected passage indices idx and return claim logits, k_eff, and optional samples."""
    idx_arr = np.asarray(idx, dtype=int)
    cid = p["cid"][idx_arr]
    has = cid >= 0
    if not has.any():
        return None

    present = np.unique(cid[has])
    K = max(2, len(present) + 1)
    pos = {int(c): j for j, c in enumerate(present)}

    r_base = r if r is not None else p["r"]
    r_i = np.asarray(r_base, dtype=float)[idx_arr]
    s = llr_vec(r_i, K)
    w = has.astype(float)
    z = np.zeros(len(present), dtype=float)
    z_samples: np.ndarray | None = None
    k_hat = float(has.sum())
    k_std = 0.0

    if method == "top1":
        j = int(np.argmax(has))
        z[pos[int(cid[j])]] = 1.0
        k_hat = 1.0
    elif method == "majority":
        for i in np.where(has)[0]:
            z[pos[int(cid[i])]] += 1.0
    elif method == "nb":
        for i in np.where(has)[0]:
            z[pos[int(cid[i])]] += s[i]
    elif method == "mmr_nb":
        keep = n_keep or max(2, len(idx_arr) // 2)
        cos = p["F"][..., 0][np.ix_(idx_arr, idx_arr)]
        rel = p["rel"][idx_arr]
        rz = (rel - rel.mean()) / (rel.std() + 1e-9)
        sel = [int(np.argmax(rz))]
        while len(sel) < min(keep, len(idx_arr)):
            cand = [i for i in range(len(idx_arr)) if i not in sel]
            sc = [mmr_lam * float(rz[i]) - (1.0 - mmr_lam) * max(float(cos[i, j]) for j in sel) for i in cand]
            sel.append(cand[int(np.argmax(sc))])
        active_sel = [i for i in sel if has[i]]
        for i in active_sel:
            z[pos[int(cid[i])]] += s[i]
        k_hat = float(len(active_sel))
    else:
        D_src = D if D is not None else p["D"]
        Dm = D_src[np.ix_(idx_arr, idx_arr)].astype(float).copy()
        Dm *= np.outer(has, has)
        np.fill_diagonal(Dm, 0.0)

        if method == "dedup":
            lab = clusters(Dm, thr)
            n_clusters = 0
            for l in np.unique(lab[has]):
                mem = np.where((lab == l) & has)[0]
                maj = Counter(int(x) for x in cid[mem]).most_common(1)[0][0]
                z[pos[maj]] += float(llr_vec(np.array([r_i[mem].mean()]), K)[0])
                n_clusters += 1
            k_hat = float(n_clusters)
        elif method == "rahadi_mc":
            w_mc, k_hat, k_std = echo_weights_rahadi_mc(Dm, has, n_samples=mpf_samples, seed=seed)
            w = np.where(has, w_mc, 0.0)
            for i in np.where(has)[0]:
                z[pos[int(cid[i])]] += w[i] * s[i]
        elif method == "echo_mpf":
            # Marginalized Provenance Fusion: Bayesian model average over sampled provenance graphs
            W_s, k_s = _sample_cluster_inverse_weights(Dm, has, n_samples=mpf_samples, seed=seed)
            S_cnt = W_s.shape[0]
            z_samples = np.zeros((S_cnt, len(present)), dtype=float)
            for i in np.where(has)[0]:
                z_samples[:, pos[int(cid[i])]] += W_s[:, i] * s[i]
            w = W_s.mean(axis=0)
            z = z_samples.mean(axis=0)
            k_hat = float(k_s.mean())
            k_std = float(k_s.std())
        elif method == "echo":
            w = np.where(has, echo_weights_soft(Dm), 0.0)
            for i in np.where(has)[0]:
                z[pos[int(cid[i])]] += w[i] * s[i]
            k_hat = float(w.sum())
        elif method == "echo_cap":
            w = np.where(has, echo_weights_cap(Dm, has, thr=thr), 0.0)
            for i in np.where(has)[0]:
                z[pos[int(cid[i])]] += w[i] * s[i]
            k_hat = float(w.sum())
        elif method == "echo_gls":
            w = echo_weights_gls(Dm, has, reg=reg, unc_alpha=0.0)
            for i in np.where(has)[0]:
                z[pos[int(cid[i])]] += w[i] * s[i]
            k_hat = float(w.sum())
        elif method == "echo_gls_unc":
            w = echo_weights_gls(Dm, has, reg=reg, unc_alpha=unc_alpha)
            for i in np.where(has)[0]:
                z[pos[int(cid[i])]] += w[i] * s[i]
            k_hat = float(w.sum())
        else:
            raise ValueError(f"Unknown fusion method: {method}")

    ok = np.array([bool(p["claim_ok"][c]) for c in present], dtype=bool)
    return dict(z=z, z_samples=z_samples, ok=ok, cids=present, k_hat=k_hat, k_std=k_std, weights=w)


def fuse_named(name: str) -> tuple[str, bool, str | None]:
    """Map display name -> (internal_method, use_oracle_Y, fixed_D_key_or_None)."""
    mapping: dict[str, tuple[str, bool, str | None]] = {
        "Top-1": ("top1", False, None),
        "Majority": ("majority", False, None),
        "Naive-Bayes": ("nb", False, None),
        "MMR+NB": ("mmr_nb", False, None),
        "Exact-dedup+NB": ("dedup", False, "D_exact"),
        "TFIDF-dedup+NB": ("dedup", False, "D_tfidf"),
        "MinHash-dedup+NB": ("dedup", False, "D_minhash"),
        "MinHash5-dedup+NB": ("dedup", False, "D_minhash5"),
        "Embed-dedup+NB": ("dedup", False, "D_embed"),
        "Skeleton-dedup+NB": ("dedup", False, "D_skeleton"),
        "EntityNov-dedup+NB": ("dedup", False, "D_entity_novelty"),
        "Hard-dedup+NB": ("dedup", False, None),
        "Rahadi-MC+NB": ("rahadi_mc", False, None),
        "ECHO": ("echo", False, None),
        "ECHO-cap": ("echo_cap", False, None),
        "ECHO-GLS": ("echo_gls", False, None),
        "ECHO-GLS-unc": ("echo_gls_unc", False, None),
        "ECHO-MPF": ("echo_mpf", False, None),
        "Hard-dedup (oracle D)": ("dedup", True, None),
        "ECHO (oracle D)": ("echo", True, None),
        "ECHO-cap (oracle D)": ("echo_cap", True, None),
    }
    return mapping[name]


def collect(
    pools: Sequence[dict[str, Any]],
    name: str,
    k: int,
    thr: float = 0.5,
    r_override: Callable[[dict[str, Any]], np.ndarray] | None = None,
    Dkey: str = "D",
    reg: float = 0.15,
    mmr_lam: float = 0.5,
    mpf_samples: int = 32,
    unc_alpha: float = 0.5,
    collapsed_oracle: bool = False,
) -> list[dict[str, Any] | None]:
    method, oracle, fixed_dkey = fuse_named(name)
    out: list[dict[str, Any] | None] = []
    for qi, p in enumerate(pools):
        if collapsed_oracle:
            # One highest-relevance representative per true origin (Rahadi 2026 D_q^collapse)
            seen: set[int] = set()
            chosen: list[int] = []
            for i in range(min(k, len(p["texts"]))):
                o = int(p["origin"][i])
                if o not in seen:
                    seen.add(o)
                    chosen.append(i)
            idx = np.array(chosen, dtype=int)
        else:
            idx = np.arange(min(k, len(p["texts"])))
        if oracle:
            D = p["Y"]
        elif fixed_dkey is not None and Dkey == "D":
            D = p[fixed_dkey]
        else:
            D = p.get(Dkey)
        r = r_override(p) if r_override is not None else None
        out.append(
            fuse(
                p,
                idx,
                method,
                D=D,
                r=r,
                thr=thr,
                reg=reg,
                mmr_lam=mmr_lam,
                mpf_samples=mpf_samples,
                seed=17 * qi + 3,
                unc_alpha=unc_alpha,
            )
        )
    return out


def eval_method(
    pv: Sequence[dict[str, Any]],
    pt: Sequence[dict[str, Any]],
    name: str,
    k: int,
    **kw: Any,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    T = fit_T(collect(pv, name, k, **kw))
    coll = collect(pt, name, k, **kw)
    conf, cor = conf_correct(coll, T)
    m = metrics_from(conf, cor)
    m["T"] = T

    # Confidence Inflation Gap against true origin-collapsed counterfactual (Rahadi 2026 Def. 3)
    coll_c = collect(pt, name, k, collapsed_oracle=True, **kw)
    conf_c, cor_c = conf_correct(coll_c, T)
    m.update(confidence_inflation_gap(conf, conf_c, cor_full=cor, cor_collapsed=cor_c))

    kh = np.array([e["k_hat"] if e else np.nan for e in coll], dtype=float)
    kt = np.array(
        [len(set(p["origin"][:k][p["cid"][:k] >= 0])) for p in pt],
        dtype=float,
    )
    m["keff_MAE"] = float(np.nanmean(np.abs(kh - kt)))
    return m, conf, cor
