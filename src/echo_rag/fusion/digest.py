"""Echo-aware evidence digest and generator prompt construction."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import numpy as np

from echo_rag.fusion.aggregators import clusters, echo_weights_soft, fuse
from echo_rag.utils.stats import softmax1


def reps_by_cluster(
    p: dict[str, Any],
    idx: Sequence[int] | np.ndarray,
    thr: float = 0.5,
) -> list[tuple[int, int]]:
    """Return (highest-relevance passage index, cluster size) per dependency cluster."""
    idx_arr = np.asarray(idx, dtype=int)
    Dm = p["D"][np.ix_(idx_arr, idx_arr)].copy()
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
) -> tuple[str, np.ndarray | None]:
    """Compute per-claim evidence digest reporting passage count vs effective independent support."""
    idx_arr = np.asarray(idx, dtype=int)
    e = fuse(p, idx_arr, "echo", D=p["D"], thr=thr)
    if e is None:
        return "", None
    pr = softmax1(np.append(T_echo * e["z"], 0.0))[:-1]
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
        lines.append(
            f"- [{tag}] Claim: {p['claim_surf'][c]} | passages={len(mem)} | "
            f"independent sources~{soft[mem].sum():.1f} | "
            f"dependency clusters={n_clust} | posterior={pr[j]:.2f}"
        )
    return "\n".join(lines), pr


def build_prompts(
    p: dict[str, Any],
    k: int,
    T_echo: float,
    tau: float = 0.5,
    thr: float = 0.5,
) -> dict[str, str]:
    """Build four prompt conditions isolating instruction effect vs clustering vs ECHO digest."""
    idx = np.arange(min(k, len(p["texts"])))
    q = p["question"]
    head = "Answer the question with a short phrase using the passages. "

    vanilla = (
        f"{head}\n\nQuestion: {q}\n\nPassages:\n"
        + render_passages(p, [(int(i), 1) for i in idx])
        + "\n\nShort answer:"
    )

    # Ablation isolating warning instruction alone without computed ECHO digest or dedup.
    vanilla_warn = (
        f"{head}Passages are NOT independent: many may copy the same origin. "
        f"Judge claims by independent support, not by repetition.\n\n"
        f"Question: {q}\n\nPassages:\n"
        + render_passages(p, [(int(i), 1) for i in idx])
        + "\n\nShort answer:"
    )

    reps = reps_by_cluster(p, idx, thr=thr)
    dedup = (
        f"{head}\n\nQuestion: {q}\n\nPassages:\n"
        + render_passages(p, [(i, 1) for i, _ in reps])
        + "\n\nShort answer:"
    )

    digest, _ = build_digest_text(p, idx, T_echo, thr=thr)
    echo = (
        f"{head}Passages are NOT independent: many may copy the same origin. "
        f"Prefer claims marked [INDEPENDENT SUPPORT] over [SINGLE-ORIGIN ECHO]. "
        f"If the best claim rests on a single dependency cluster and its posterior is below {tau}, "
        f"reply exactly 'Unsure'.\n\n"
        f"Question: {q}\n\n"
        f"Passages (one per dependency cluster):\n"
        + render_passages(p, reps, show_counts=True)
        + f"\n\nEvidence digest:\n{digest}\n\nShort answer:"
    )

    return dict(vanilla=vanilla, vanilla_warn=vanilla_warn, dedup=dedup, echo=echo)
