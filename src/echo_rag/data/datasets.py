"""Additional public dataset loaders: HotpotQA (CC-BY-SA-4.0) and RAMDocs (MIT)."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
from tqdm.auto import tqdm

from echo_rag.backends.base import Backend
from echo_rag.config import EchoConfig
from echo_rag.utils.text import contains_ans, norm


def load_hotpotqa_questions(
    n_q: int,
    out_dir: Path,
    mock: bool = False,
) -> list[dict[str, Any]]:
    """Load HotpotQA distractor validation questions (CC-BY-SA-4.0) into base schema.

    Each Wikipedia context paragraph acts as a distinct source document (domain = title slug),
    enabling multi-hop stress testing under echo injection.
    """
    cache_f = out_dir / "cache" / f"hotpotqa_n{n_q}_{'mock' if mock else 'hf'}.pkl"
    if cache_f.exists():
        with cache_f.open("rb") as f:
            return pickle.load(f)

    if mock:
        return []

    from datasets import load_dataset

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation", streaming=True)
    recs: list[dict[str, Any]] = []
    for ex in tqdm(ds, desc="HotpotQA validation", total=n_q * 2):
        ans_raw = str(ex.get("answer", "")).strip()
        ans_norm = norm(ans_raw)
        if not ans_norm or ans_norm in ("yes", "no"):
            # Skip binary yes/no for extractive answer-substitution echo injection clarity
            continue
        ctx = ex.get("context", {})
        titles = ctx.get("title", [])
        sents_list = ctx.get("sentences", [])
        docs = []
        for title, sents in zip(titles, sents_list):
            text = " ".join(str(s).strip() for s in sents if str(s).strip())
            if len(text.split()) < 10:
                continue
            slug = norm(str(title)).replace(" ", "-")[:40] or "wiki"
            docs.append(
                dict(
                    text=text,
                    domain=f"wiki.{slug}.org",
                    has_ans=contains_ans(text, [ans_norm]),
                )
            )
        if len(docs) >= 4 and sum(d["has_ans"] for d in docs) >= 1:
            # Ensure >=2 answer-bearing docs or include supporting context cleanly
            if sum(d["has_ans"] for d in docs) >= 2:
                recs.append(
                    dict(
                        qid=f"hp_{ex['id']}",
                        question=str(ex["question"]),
                        aliases=[ans_norm],
                        gold=ans_raw,
                        docs=docs,
                    )
                )
        if len(recs) >= n_q:
            break

    with cache_f.open("wb") as f:
        pickle.dump(recs, f)
    return recs


def load_ramdocs_questions(
    n_q: int,
    out_dir: Path,
    mock: bool = False,
) -> list[dict[str, Any]]:
    """Load HanNight/RAMDocs (MIT license, Wang et al. COLM 2025) into base schema.

    RAMDocs contains authentic ambiguous/conflicting/misinformation/noise documents per query.
    We convert unambiguous items (single gold answer cluster or merged aliases) and retain
    provided `wrong_answers` for conflict evaluation without altering the source documents.
    """
    cache_f = out_dir / "cache" / f"ramdocs_n{n_q}_{'mock' if mock else 'hf'}.pkl"
    if cache_f.exists():
        with cache_f.open("rb") as f:
            return pickle.load(f)

    if mock:
        return []

    from datasets import load_dataset

    ds = load_dataset("HanNight/RAMDocs", split="test", streaming=True)
    recs: list[dict[str, Any]] = []
    for idx, ex in enumerate(tqdm(ds, desc="RAMDocs test", total=n_q * 2)):
        gold_list = [str(g).strip() for g in (ex.get("gold_answers") or []) if norm(str(g))]
        wrong_list = [str(w).strip() for w in (ex.get("wrong_answers") or []) if norm(str(w))]
        raw_docs = ex.get("documents") or []
        if not gold_list or len(raw_docs) < 3:
            continue
        aliases = sorted({norm(g) for g in gold_list if norm(g)}, key=len, reverse=True)
        # Also strip trailing unit words like 'people' when matching short numeric answers
        docs = []
        for di, d in enumerate(raw_docs):
            txt = str(d.get("text", "") if isinstance(d, dict) else d).strip()
            if len(txt.split()) < 8:
                continue
            docs.append(
                dict(
                    text=txt,
                    domain=f"ramdoc{di}.corpus.local",
                    has_ans=contains_ans(txt, aliases),
                    is_wrong=bool(wrong_list and contains_ans(txt, [norm(w) for w in wrong_list if norm(w)])),
                )
            )
        if len(docs) >= 3 and sum(d["has_ans"] for d in docs) >= 1:
            recs.append(
                dict(
                    qid=f"rd_{idx}",
                    question=str(ex["question"]),
                    aliases=aliases,
                    gold=gold_list[0],
                    wrong_answers=wrong_list,
                    docs=docs,
                )
            )
        if len(recs) >= n_q:
            break

    with cache_f.open("wb") as f:
        pickle.dump(recs, f)
    return recs
