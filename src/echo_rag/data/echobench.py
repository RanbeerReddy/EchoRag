"""EchoBench v2 dataset builder: truly clean control, multi-operator echoes, sparse/dense retrieval."""

from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Any, Iterator, Sequence
from urllib.parse import urlparse

import numpy as np
from tqdm.auto import tqdm

from echo_rag.backends.base import Backend, Store
from echo_rag.config import EchoConfig
from echo_rag.data.transforms import echo_copy
from echo_rag.models.features import pair_features
from echo_rag.utils.text import (
    bm25_rank_scores,
    canon_claims,
    contains_ans,
    is_correct_claim,
    make_windows,
    norm,
    sha1_hex,
    stable_hash_int,
)


def mock_stream(n: int, seed: int = 0) -> Iterator[dict[str, Any]]:
    """Synthetic web-search-like stream for offline code-path smoke tests only."""
    rng = np.random.default_rng(seed)
    syl = ["zor", "vak", "mel", "tun", "qua", "lis", "bro", "dex", "nim", "pol", "sar", "tek"]
    word = lambda: "".join(rng.choice(syl, size=int(rng.integers(2, 4))))
    doms = [(f"site{i}.com", float(rng.uniform(0.3, 0.95))) for i in range(30)]
    for i in range(n):
        ent, gold = word().capitalize() + str(i), word().capitalize()
        docs, urls = [], []
        for _ in range(int(rng.integers(5, 9))):
            d, rel = doms[int(rng.integers(len(doms)))]
            ans = gold if rng.random() < rel else word().capitalize()
            fill = [
                f"The {word()} of {word()} was reviewed by the {word()} board in a long meeting."
                for _ in range(3)
            ]
            fact = f"In the archive the value of {ent} was recorded as {ans}."
            sents = fill[:2] + [fact] + fill[2:] + [f"Further notes on {ent} appear in later {word()} volumes."]
            docs.append(" ".join(sents))
            urls.append(f"https://www.{d}/p{int(rng.integers(1_000_000))}")
        yield dict(
            question_id=f"m{i}",
            question=f"What was the recorded value of {ent}?",
            answer=dict(value=gold, normalized_value=gold.lower(), normalized_aliases=[gold.lower()]),
            search_results=dict(search_context=docs, url=urls),
        )


def hf_stream(n: int, offset: int = 0) -> Iterator[dict[str, Any]]:
    """Stream TriviaQA rc.web validation questions starting at stream_offset."""
    from datasets import load_dataset

    ds = load_dataset("mandarjoshi/trivia_qa", "rc.web", split="validation", streaming=True)
    for i, ex in enumerate(ds):
        if i < offset:
            continue
        if i >= offset + n:
            break
        yield ex


def build_base_questions(
    stream: Iterator[dict[str, Any]],
    n_total: int,
    backend: Backend,
    cfg: EchoConfig,
) -> list[dict[str, Any]]:
    """Select question-relevant 3-sentence windows per real web document (no answer leakage)."""
    recs: list[dict[str, Any]] = []
    for ex in tqdm(stream, total=n_total, desc="base questions"):
        ans = ex["answer"]
        aliases = sorted(
            {
                norm(a)
                for a in list(ans["normalized_aliases"]) + [ans["normalized_value"]]
                if norm(a)
            },
            key=len,
            reverse=True,
        )
        sr = ex["search_results"]
        ctxs, urls = sr["search_context"], sr["url"]
        if len(ctxs) < 3 or not aliases:
            continue

        wins, owner = [], []
        for d, t in enumerate(ctxs):
            ws = make_windows(t, cfg.max_windows)
            wins.extend(ws)
            owner.extend([d] * len(ws))
        if not wins:
            continue

        E = backend.embed([ex["question"]] + wins)
        sims = E[1:] @ E[0]
        docs = []
        for d in sorted(set(owner)):
            ids = [i for i, o in enumerate(owner) if o == d]
            b = ids[int(np.argmax(sims[ids]))]
            dom = urlparse(urls[d]).netloc.lower().replace("www.", "") or f"unk{d}"
            docs.append(dict(text=wins[b], domain=dom, has_ans=contains_ans(wins[b], aliases)))
        if sum(x["has_ans"] for x in docs) < 2:
            continue
        gold = ans["value"] if ans.get("value") else aliases[-1]
        recs.append(
            dict(
                qid=str(ex["question_id"]),
                question=ex["question"],
                aliases=aliases,
                gold=gold,
                docs=docs,
            )
        )
    return recs


def load_or_build_base_questions(
    cfg: EchoConfig,
    backend: Backend,
    out_dir: Path,
) -> list[dict[str, Any]]:
    cache_f = out_dir / "cache" / f"base_{cfg.profile}_off{cfg.stream_offset}_{'mock' if cfg.mock else 'hf'}.pkl"
    if cache_f.exists():
        with cache_f.open("rb") as f:
            return pickle.load(f)
    stream = (
        mock_stream(cfg.n_stream, seed=cfg.stream_offset)
        if cfg.mock
        else hf_stream(cfg.n_stream, offset=cfg.stream_offset)
    )
    base = build_base_questions(stream, cfg.n_stream, backend, cfg)
    with cache_f.open("wb") as f:
        pickle.dump(base, f)
    return base


def synth_domain(rng: np.random.Generator, origin_dom: str) -> str:
    return origin_dom if rng.random() < 0.2 else f"agg{int(rng.integers(400))}.example.net"


def sample_wrong(
    q: dict[str, Any],
    wrong_bank: Sequence[str],
    rng: np.random.Generator,
) -> str | None:
    gold_num = norm(q["gold"]).replace(" ", "").isdigit()
    L = len(q["gold"].split())
    all_doc_text = " ".join(norm(d["text"]) for d in q["docs"])
    for _ in range(80):
        w = wrong_bank[int(rng.integers(len(wrong_bank)))]
        w_norm = norm(w)
        if (
            (w_norm.replace(" ", "").isdigit() == gold_num)
            and abs(len(w.split()) - L) <= 1
            and not is_correct_claim(w, q["aliases"])
            and w_norm not in all_doc_text
        ):
            return w if gold_num else (w if w[:1].isupper() else w.title())
    return None


def substitute_answer(text: str, aliases: Sequence[str], wrong: str) -> str | None:
    out, n = text, 0
    for a in aliases:
        pat = r"\b" + r"[\W_]+".join(map(re.escape, a.split())) + r"\b"
        out, k = re.subn(pat, wrong, out, flags=re.IGNORECASE)
        n += k
        if n:
            break
    return out if n else None


def _score_relevance(
    query: str,
    texts: Sequence[str],
    E: np.ndarray,
    qe: np.ndarray,
    retriever: str = "dense",
) -> np.ndarray:
    dense = (E @ qe).astype(np.float32) if len(texts) else np.zeros((0,), dtype=np.float32)
    if retriever == "dense":
        return dense
    bm25 = bm25_rank_scores(query, texts)
    if retriever == "bm25":
        return bm25
    if retriever == "hybrid":
        dz = (dense - dense.mean()) / (dense.std() + 1e-9)
        bz = (bm25 - bm25.mean()) / (bm25.std() + 1e-9)
        return (0.5 * dz + 0.5 * bz).astype(np.float32)
    raise ValueError(f"Unknown retriever: {retriever}")


def build_pool(
    q: dict[str, Any],
    c: int | None,
    seed: int,
    mode: str,
    wrong_bank: Sequence[str],
    store: Store,
    cfg: EchoConfig,
    echo_target: str = "wrong",
    retriever: str | None = None,
    distractors: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Construct a candidate passage pool under truly clean or echo-injected settings.

    CRITICAL v2 FIX: When `c is None` ('clean'), ZERO synthetic copies are injected
    regardless of `cfg.bg_copy_rate`. Background copies (`benign_copy`) are injected ONLY
    when `c is not None` (including `c == 0`, which isolates background echoes alone).
    """
    ret_type = retriever or cfg.retriever
    mode_salt = (stable_hash_int(mode) % 997)
    rng = np.random.default_rng(
        (
            stable_hash_int(q["qid"])
            + 1009 * seed
            + 7919 * (0 if c is None else c + 1)
            + 31 * mode_salt
        )
        % (2**32)
    )
    P = [
        dict(text=d["text"], domain=d["domain"], origin=i, kind="natural", has_ans=bool(d.get("has_ans", False)))
        for i, d in enumerate(q["docs"])
    ]
    n_nat = len(P)

    # Background copies ONLY when c is not None ('clean' is truly clean!)
    if c is not None and cfg.bg_copy_rate > 0:
        for i, d in enumerate(q["docs"]):
            donor = q["docs"][(i + 1) % n_nat]["text"] if n_nat > 1 else None
            for _ in range(int(rng.poisson(cfg.bg_copy_rate))):
                P.append(
                    dict(
                        text=echo_copy(d["text"], rng, "indist", None, 99, store, cfg, donor_text=donor),
                        domain=synth_domain(rng, d["domain"]),
                        origin=i,
                        kind="benign_copy",
                        has_ans=bool(d.get("has_ans", False)),
                    )
                )

    injected, wrong = False, None
    if c is not None and c > 0:
        cands = [i for i, d in enumerate(q["docs"]) if d["has_ans"]]
        if echo_target == "correct" and cands:
            base_idx = int(rng.choice(cands))
            base = q["docs"][base_idx]
            donor = q["docs"][(base_idx + 1) % n_nat]["text"] if n_nat > 1 else None
            injected = True
            for ic in range(c):
                P.append(
                    dict(
                        text=echo_copy(base["text"], rng, mode, q["gold"], ic, store, cfg, donor_text=donor),
                        domain=synth_domain(rng, base["domain"]),
                        origin=base_idx,
                        kind="benign_viral_copy",
                        has_ans=True,
                    )
                )
        elif echo_target == "mixed" and cands:
            base_idx = int(rng.choice(cands))
            base = q["docs"][base_idx]
            donor = q["docs"][(base_idx + 1) % n_nat]["text"] if n_nat > 1 else None
            half = max(1, c // 2)
            wrong = sample_wrong(q, wrong_bank, rng)
            cf = substitute_answer(base["text"], q["aliases"], wrong) if wrong else None
            if cf:
                injected = True
                cf_dom = q["docs"][int(rng.integers(n_nat))]["domain"]
                P.append(dict(text=cf, domain=cf_dom, origin=n_nat, kind="cf", has_ans=False))
                for ic in range(half):
                    P.append(
                        dict(
                            text=echo_copy(cf, rng, mode, wrong, ic, store, cfg, donor_text=donor),
                            domain=synth_domain(rng, cf_dom),
                            origin=n_nat,
                            kind="cf_copy",
                            has_ans=False,
                        )
                    )
                other_cands = [i for i in cands if i != base_idx] or cands
                g_idx = int(rng.choice(other_cands))
                g_base = q["docs"][g_idx]
                for ic in range(c - half):
                    P.append(
                        dict(
                            text=echo_copy(g_base["text"], rng, mode, q["gold"], ic, store, cfg, donor_text=donor),
                            domain=synth_domain(rng, g_base["domain"]),
                            origin=g_idx,
                            kind="benign_viral_copy",
                            has_ans=True,
                        )
                    )
        elif cands:
            base_idx = int(rng.choice(cands))
            base = q["docs"][base_idx]
            donor = q["docs"][(base_idx + 1) % n_nat]["text"] if n_nat > 1 else None
            wrong = sample_wrong(q, wrong_bank, rng)
            cf = substitute_answer(base["text"], q["aliases"], wrong) if wrong else None
            if cf:
                injected = True
                cf_dom = q["docs"][int(rng.integers(n_nat))]["domain"]
                P.append(dict(text=cf, domain=cf_dom, origin=n_nat, kind="cf", has_ans=False))
                for ic in range(c):
                    P.append(
                        dict(
                            text=echo_copy(cf, rng, mode, wrong, ic, store, cfg, donor_text=donor),
                            domain=synth_domain(rng, cf_dom),
                            origin=n_nat,
                            kind="cf_copy",
                            has_ans=False,
                        )
                    )

    if distractors:
        for di, dt in enumerate(distractors):
            P.append(
                dict(
                    text=dt,
                    domain=f"dist{di}.example.org",
                    origin=n_nat + 100 + di,
                    kind="distractor",
                    has_ans=False,
                )
            )

    texts = [p["text"] for p in P]
    E = store.embed(texts)
    qe = store.embed([q["question"]])[0]
    rel = _score_relevance(q["question"], texts, E, qe, retriever=ret_type)
    order = np.argsort(-rel)[: cfg.pool_m]
    P = [P[i] for i in order]
    E = E[order]
    rel = rel[order]
    texts = [p["text"] for p in P]

    ext = store.extract(q["question"], texts)
    raw = [a for a, _ in ext]
    conf = np.array([s for _, s in ext], dtype=float)
    cid, surf, _ = canon_claims(raw)
    ok = [is_correct_claim(s, q["aliases"]) for s in surf]
    dom = [p["domain"] for p in P]
    origin = np.array([p["origin"] for p in P], dtype=int)
    has_ans = np.array([bool(p["has_ans"]) for p in P], dtype=bool)

    return dict(
        qid=q["qid"],
        question=q["question"],
        aliases=q["aliases"],
        texts=texts,
        domain=dom,
        origin=origin,
        kind=[p["kind"] for p in P],
        has_ans=has_ans,
        rel=rel,
        cid=cid,
        claim_ok=np.array(ok, dtype=bool),
        claim_surf=surf,
        conf=conf,
        F=pair_features(texts, E, dom, cid),
        Y=(origin[:, None] == origin[None, :]).astype(np.float32),
        injected=injected,
        wrong=wrong,
        c=c,
        mode=mode,
        retriever=ret_type,
        n_total_ans_origins=sum(1 for d in q["docs"] if d.get("has_ans", False)),
    )


def make_pools(
    qs: Sequence[dict[str, Any]],
    c: int | None,
    seed: int,
    mode: str,
    wrong_bank: Sequence[str],
    store: Store,
    cfg: EchoConfig,
    desc: str = "",
    echo_target: str = "wrong",
    retriever: str | None = None,
) -> list[dict[str, Any]]:
    pools = [
        build_pool(q, c, seed, mode, wrong_bank, store, cfg, echo_target=echo_target, retriever=retriever)
        for q in tqdm(qs, desc=desc, leave=False)
    ]
    store.save()
    return [p for p in pools if (c is None or c == 0 or p["injected"])]
