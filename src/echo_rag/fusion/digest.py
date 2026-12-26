"""Echo-aware evidence digest and generator prompt construction (including dedup baselines)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import numpy as np

from echo_rag.fusion.aggregators import clusters, echo_weights_soft, fuse
from echo_rag.utils.stats import entry_probs, softmax1


def reps_by_cluster(
    p: dict[str, Any],
    idx: Sequence[int] | np.ndarray,
    D_override: np.ndarray | None = None,
    thr: float = 0.5,
) -> list[tuple[int, int]]:
    """Return (highest-relevance passage index, cluster size) per dependency cluster."""
    idx_arr = np.asarray(idx, dtype=int)
    D_src = D_override if D_override is not None else p["D"]
    Dm = D_src[np.ix_(idx_arr, idx_arr)].copy()
    np.fill_diagonal(Dm, 0.0)
    lab = clusters(Dm, thr)
    groups: dict[int, list[int]] = defaultdict(list)
    for j, l in enumerate(lab):
        groups[int(l)].append(int(idx_arr[j]))
    return [(sorted(v, key=lambda i: -float(p["rel"][i]))[0], len(v)) for v in groups.values()]


def render_passages(
    p: dict[str, Any],
    items: Sequence[tuple[int, int]],
    show_counts: bool = False,
) -> str:
    lines: list[str] = []
    for n, (i, cnt) in enumerate(items, 1):
        extra = (
            f" [shown once; {cnt} near-duplicate passages from different sites]"
            if (show_counts and cnt > 1)
            else ""
        )
        lines.append(f"[{n}] ({p['domain'][i]}){extra} {p['texts'][i]}")
    return "\n".join(lines)


def build_digest_text(
    p: dict[str, Any],
    idx: Sequence[int] | np.ndarray,
    T_echo: float,
    thr: float = 0.5,
    use_mpf: bool = False,
    mpf_samples: int = 32,
) -> tuple[str, np.ndarray | None]:
    """Compute per-claim evidence digest reporting passage count vs effective independent support."""
    idx_arr = np.asarray(idx, dtype=int)
    method = "echo_mpf" if use_mpf else "echo"
    e = fuse(p, idx_arr, method, D=p["D"], thr=thr, mpf_samples=mpf_samples)
    if e is None:
        return "", None
    pr = entry_probs(e, T_echo) if use_mpf else softmax1(np.append(T_echo * e["z"], 0.0))[:-1]
    has = p["cid"][idx_arr] >= 0
    Dm = p["D"][np.ix_(idx_arr, idx_arr)].copy()
    np.fill_diagonal(Dm, 0.0)
    soft = echo_weights_soft(Dm)
    lab = clusters(Dm, thr)

    lines: list[str] = []
    for j in np.argsort(-pr):
        c = int(e["cids"][j])
        mem = np.where(has & (p["cid"][idx_arr] == c))[0]
        n_clust = len(set(int(x) for x in lab[mem]))
        tag = (
            "SINGLE-ORIGIN ECHO"
            if n_clust == 1 and len(mem) > 1
            else ("INDEPENDENT SUPPORT" if n_clust >= 2 else "SINGLE SOURCE")
        )
        unc_txt = f" (k_eff={e['k_hat']:.1f}+/-{e['k_std']:.1f})" if use_mpf else ""
        lines.append(
            f"- [{tag}] Claim: {p['claim_surf'][c]} | passages={len(mem)} | "
            f"independent sources~{soft[mem].sum():.1f}{unc_txt} | "
            f"dependency clusters={n_clust} | posterior={pr[j]:.2f}"
        )
    return "\n".join(lines), pr


def build_prompts(
    p: dict[str, Any],
    k: int,
    T_echo: float,
    tau: float = 0.5,
    thr: float = 0.5,
    minhash_thr: float = 0.5,
    embed_thr: float = 0.85,
) -> dict[str, str]:
    """Build matched prompt conditions comparing raw, warning, heuristic dedup, ECHO dedup, and digest."""
    idx = np.arange(min(k, len(p["texts"])))
    q = p["question"]
    head = "Answer the question with a short phrase only using the passages. "

    vanilla = (
        f"{head}\n\nQuestion: {q}\n\nPassages:\n"
        + render_passages(p, [(int(i), 1) for i in idx])
        + "\n\nShort answer:"
    )

    vanilla_warn = (
        f"{head}Passages are NOT independent: many may copy the same origin. "
        f"Count each independent source once, not by repetition.\n\n"
        f"Question: {q}\n\nPassages:\n"
        + render_passages(p, [(int(i), 1) for i in idx])
        + "\n\nShort answer:"
    )

    out: dict[str, str] = dict(vanilla=vanilla, vanilla_warn=vanilla_warn)

    # Heuristic dedup baselines (matched prompt template!)
    if "D_exact" in p:
        reps_ex = reps_by_cluster(p, idx, D_override=p["D_exact"], thr=0.5)
        out["exact_dedup"] = (
            f"{head}\n\nQuestion: {q}\n\nPassages:\n"
            + render_passages(p, [(i, 1) for i, _ in reps_ex])
            + "\n\nShort answer:"
        )
    if "D_minhash" in p:
        reps_mh = reps_by_cluster(p, idx, D_override=p["D_minhash"], thr=minhash_thr)
        out["minhash_dedup"] = (
            f"{head}\n\nQuestion: {q}\n\nPassages:\n"
            + render_passages(p, [(i, 1) for i, _ in reps_mh])
            + "\n\nShort answer:"
        )
    if "D_embed" in p:
        reps_em = reps_by_cluster(p, idx, D_override=p["D_embed"], thr=embed_thr)
        out["embed_dedup"] = (
            f"{head}\n\nQuestion: {q}\n\nPassages:\n"
            + render_passages(p, [(i, 1) for i, _ in reps_em])
            + "\n\nShort answer:"
        )

    reps = reps_by_cluster(p, idx, thr=thr)
    out["dedup"] = (
        f"{head}\n\nQuestion: {q}\n\nPassages:\n"
        + render_passages(p, [(i, 1) for i, _ in reps])
        + "\n\nShort answer:"
    )

    digest, _ = build_digest_text(p, idx, T_echo, thr=thr, use_mpf=False)
    out["echo"] = (
        f"{head}Passages are NOT independent: many may copy the same origin. "
        f"Prefer claims marked [INDEPENDENT SUPPORT] over [SINGLE-ORIGIN ECHO]. "
        f"If the best claim rests on a single dependency cluster and its posterior is below {tau}, "
        f"reply exactly 'Unsure'.\n\n"
        f"Question: {q}\n\n"
        f"Passages (one per dependency cluster):\n"
        + render_passages(p, reps, show_counts=True)
        + f"\n\nEvidence digest:\n{digest}\n\nShort answer:"
    )

    digest_mpf, _ = build_digest_text(p, idx, T_echo, thr=thr, use_mpf=True)
    out["echo_mpf"] = (
        f"{head}Each passage below represents one estimated source cluster. "
        f"Rely on the claim with the strongest independent support (not raw passage count). "
        f"If evidence is insufficient (posterior < {tau}), reply 'Unsure'.\n\n"
        f"Question: {q}\n\n"
        f"Evidence summary:\n{digest_mpf}\n\n"
        f"Passages:\n"
        + render_passages(p, reps, show_counts=False)
        + "\n\nShort answer:"
    )
    return out
