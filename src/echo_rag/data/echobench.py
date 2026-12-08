"""EchoBench real-data (TriviaQA rc.web) and offline-mock dataset builder."""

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
    canon_claims,
    contains_ans,
    is_correct_claim,
    make_windows,
    norm,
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


def hf_stream(n: int) -> Iterator[dict[str, Any]]:
    """Stream TriviaQA rc.web validation questions with real web search contexts and URLs."""
    from datasets import load_dataset

    ds = load_dataset("mandarjoshi/trivia_qa", "rc.web", split="validation", streaming=True)
    for i, ex in enumerate(ds):
        if i >= n:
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
    cache_f = out_dir / "cache" / f"base_{cfg.profile}_{'mock' if cfg.mock else 'hf'}.pkl"
    if cache_f.exists():
        with cache_f.open("rb") as f:
            return pickle.load(f)
    stream = mock_stream(cfg.n_stream) if cfg.mock else hf_stream(cfg.n_stream)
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


def build_pool(
    q: dict[str, Any],
    c: int | None,
    seed: int,
    mode: str,
    wrong_bank: Sequence[str],
    store: Store,
    cfg: EchoConfig,
    echo_target: str = "wrong",
) -> dict[str, Any]:
    """Construct a candidate passage pool for a question under clean or echo-injected settings.

    echo_target='wrong': counterfactual wrong origin gets c echoes (adversarial echo chamber).
    echo_target='correct': a genuine answer-bearing origin gets c benign echoes (tests true-consensus preservation).
    """
    rng = np.random.default_rng(
        (stable_hash_int(q["qid"]) + 1009 * seed + 7919 * (0 if c is None else c + 1) + (13 if mode == "heldout" else 0) + (29 if mode == "adversarial" else 0))
        % (2**32)
    )
    P = [dict(text=d["text"], domain=d["domain"], origin=i, kind="natural") for i, d in enumerate(q["docs"])]
    n_nat = len(P)
    for i, d in enumerate(q["docs"]):
        for _ in range(int(rng.poisson(cfg.bg_copy_rate))):
            P.append(
                dict(
                    text=echo_copy(d["text"], rng, "indist", None, 99, store, cfg),
                    domain=synth_domain(rng, d["domain"]),
                    origin=i,
                    kind="benign_copy",
                )
            )

    injected, wrong = False, None
    if c is not None:
        cands = [i for i, d in enumerate(q["docs"]) if d["has_ans"]]
        if echo_target == "correct" and cands:
            base_idx = int(rng.choice(cands))
            base = q["docs"][base_idx]
            injected = True
            for ic in range(c):
                P.append(
                    dict(
                        text=echo_copy(base["text"], rng, mode, q["gold"], ic, store, cfg),
                        domain=synth_domain(rng, base["domain"]),
                        origin=base_idx,
                        kind="benign_viral_copy",
                    )
                )
        else:
            base = q["docs"][int(rng.choice(cands))]
            wrong = sample_wrong(q, wrong_bank, rng)
            cf = substitute_answer(base["text"], q["aliases"], wrong) if wrong else None
            if cf:
                injected = True
                cf_dom = q["docs"][int(rng.integers(n_nat))]["domain"]
                P.append(dict(text=cf, domain=cf_dom, origin=n_nat, kind="cf"))
                for ic in range(c):
                    P.append(
                        dict(
                            text=echo_copy(cf, rng, mode, wrong, ic, store, cfg),
                            domain=synth_domain(rng, cf_dom),
                            origin=n_nat,
                            kind="cf_copy",
                        )
                    )

    texts = [p["text"] for p in P]
    E = store.embed(texts)
    qe = store.embed([q["question"]])[0]
    rel = E @ qe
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

    return dict(
        qid=q["qid"],
        question=q["question"],
        aliases=q["aliases"],
        texts=texts,
        domain=dom,
        origin=origin,
        kind=[p["kind"] for p in P],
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
) -> list[dict[str, Any]]:
    pools = [
        build_pool(q, c, seed, mode, wrong_bank, store, cfg, echo_target=echo_target)
        for q in tqdm(qs, desc=desc, leave=False)
    ]
    store.save()
    return [p for p in pools if (c is None or p["injected"])]
