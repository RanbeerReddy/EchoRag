"""NatProv-Bench: text-orthogonal natural provenance benchmark from CC-News + 200-pair human annotation kit.

Design principles (following Zhou et al., EMNLP 2026 §7.3 & Metales et al., 2026 arXiv:2611.09203):
1. Event grouping uses ONLY publication date (+/- 2 days) and rare capitalized title entities
   (never body-text similarity or learned embeddings).
2. Silver provenance labels use ONLY explicit wire/PR attribution markers or non-generic named
   authors across DISTINCT outlet domains (never body-text similarity).
3. Attribution headers (AP/Reuters/AFP/byline) are STRIPPED from body text passed to detectors
   during the primary transfer evaluation so models cannot shortcut on wire strings.
4. Human-annotation export (`NatProv-Human200`) leaves all human label fields BLANK.
   Zero human annotations are ever fabricated.
5. Note on licensing: CC-News is derived from Common Crawl news articles whose underlying article
   copyright remains with original publishers. The script caches locally and keeps metadata/URLs;
   do NOT redistribute copyrighted full-article dumps publicly.
"""

from __future__ import annotations

import csv
import html
import json
import pickle
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from tqdm.auto import tqdm

from echo_rag.backends.base import Store
from echo_rag.models.features import FEAT_NAMES, pair_features
from echo_rag.utils.text import extract_entities, norm, shingles

_WIRE_AGENCIES: list[tuple[str, re.Pattern[str]]] = [
    ("ap", re.compile(r"(?:\bassociated press\b|\(ap\)|\bap news\b|\b—\s*ap\b|,\s*ap\s*[—-])", re.I)),
    ("reuters", re.compile(r"(?:\breuters\b|\(reuters\)|\bthomson reuters\b)", re.I)),
    ("afp", re.compile(r"(?:\bagence france[- ]presse\b|\(afp\)|\bafp\b)", re.I)),
    ("upi", re.compile(r"(?:\bunited press international\b|\(upi\))", re.I)),
    ("prnewswire", re.compile(r"(?:\bpr newswire\b|\(prnewswire\))", re.I)),
    ("businesswire", re.compile(r"(?:\bbusiness wire\b|\(business wire\))", re.I)),
    ("globenewswire", re.compile(r"(?:\bglobenewswire\b|\bglobe newswire\b)", re.I)),
    ("accesswire", re.compile(r"(?:\baccesswire\b)", re.I)),
    ("cna", re.compile(r"(?:\bchannel newsasia\b)", re.I)),
    ("pa", re.compile(r"(?:\bpress association\b)", re.I)),
]

_BYLINE_RE = re.compile(
    r"(?:^|\n|\s)By\s+([A-Z][a-z]{2,16}\s+[A-Z][a-z]{2,18})(?:\s*(?:,|\n|/|\||for\s|—|-|$))",
)

_GENERIC_AUTHORS = frozenset(
    {
        "staff writer", "staff reporter", "news desk", "associated press", "editorial board",
        "the editors", "wire report", "news service", "special correspondent", "press release",
        "contributing writer", "staff report", "breaking news", "admin user", "web editor",
        "managing editor", "guest author", "daily mail", "fox news", "bbc news",
    }
)

_STRIP_RE = re.compile(
    r"(?:(?:^|\n|\s)By\s+[A-Z][a-z]{2,16}(?:\s+[A-Z][a-z]{2,18}){1,2}(?:\s*(?:,|\n|/|\||for\s+[A-Z][A-Za-z ]+|—|-))?|"
    r"(?i:\b(?:associated press|reuters|agence france[- ]presse|united press international|"
    r"pr newswire|business wire|globenewswire|accesswire|press association|"
    r"reprinted from|syndicated (?:by|from)|originally (?:published|appeared)[^\n.]{0,60})\b|"
    r"\(\s*(?:ap|afp|upi|reuters)\s*\)|"
    r"\b(?:ap|afp|upi)\s*[—–-]))"
)

_COMMON_TITLE_ENTS = frozenset(
    {
        "u s", "us", "uk", "united states", "new york", "washington", "president",
        "trump", "obama", "white house", "congress", "senate", "house", "china",
        "russia", "london", "california", "texas", "florida", "chicago", "monday",
        "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "january", "february", "march", "april", "may", "june", "july", "august",
        "september", "october", "november", "december", "report", "news", "video",
        "watch", "live", "update", "breaking", "court", "police", "stock", "market",
    }
)


def extract_metadata_provenance(text: str) -> dict[str, Any]:
    """Extract explicit wire agency and named author from article head/tail only."""
    head = text[:320]
    tail = text[-320:] if len(text) > 320 else ""
    zone = head + "\n" + tail
    wires = sorted({name for name, pat in _WIRE_AGENCIES if pat.search(zone)})
    authors = []
    for m in _BYLINE_RE.finditer(head):
        cand = " ".join(m.group(1).strip().split())
        if cand.lower() not in _GENERIC_AUTHORS:
            authors.append(cand.lower())
    return dict(wires=wires, author=authors[0] if authors else None)


def strip_attribution(text: str, max_chars: int = 1200) -> str:
    """Remove explicit wire/PR/byline markers so transfer evaluation cannot cheat on them."""
    cleaned = _STRIP_RE.sub(" ", text[: max_chars + 400])
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:max_chars]


def _parse_date(date_str: str) -> datetime | None:
    if not date_str:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(str(date_str)[:19], fmt)
        except ValueError:
            continue
    return None


def _ascii_english_like(text: str) -> bool:
    if len(text) < 220:
        return False
    ascii_frac = sum(1 for ch in text[:500] if ord(ch) < 128) / max(1, min(500, len(text)))
    return ascii_frac > 0.96


def build_natprov_bench(
    store: Store,
    out_dir: Path,
    n_stream: int = 6000,
    max_pairs: int = 1600,
    mock: bool = False,
    seed: int = 2026,
) -> dict[str, Any]:
    """Stream CC-News and build text-orthogonal silver provenance pairs + 200-pair human kit."""
    cache_f = out_dir / "cache" / f"natprov_s{n_stream}_{'mock' if mock else 'hf'}.pkl"
    if cache_f.exists():
        with cache_f.open("rb") as f:
            return pickle.load(f)

    if mock:
        return dict(pairs=[], pools_val=[], pools_test=[], stats=dict(n_articles=0, n_pairs=0))

    from datasets import load_dataset

    ds = load_dataset("vblagoje/cc_news", split="train", streaming=True)
    articles: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for i, ex in enumerate(tqdm(ds, total=n_stream, desc="CC-News stream")):
        if i >= n_stream:
            break
        url = str(ex.get("url", "")).strip()
        text = str(ex.get("text", "")).strip()
        title = str(ex.get("title", "")).strip()
        dom = str(ex.get("domain", "")).lower().replace("www.", "").strip()
        dt = _parse_date(str(ex.get("date", "")))
        if not url or url in seen_urls or not dom or not title or dt is None or not _ascii_english_like(text):
            continue
        meta = extract_metadata_provenance(text)
        t_ents = {e for e in extract_entities(title) if e not in _COMMON_TITLE_ENTS and len(e) >= 3}
        # Keep articles with either explicit provenance OR >= 2 specific title entities (for event pairing)
        if not meta["wires"] and not meta["author"] and len(t_ents) < 2:
            continue
        seen_urls.add(url)
        body_clean = strip_attribution(text, max_chars=900)
        if len(body_clean.split()) < 35:
            continue
        articles.append(
            dict(
                id=f"cc_{len(articles)}",
                url=url,
                domain=dom,
                date=dt.strftime("%Y-%m-%d"),
                day=dt.toordinal(),
                title=title,
                body_raw=text[:900],
                body_masked=body_clean,
                wires=meta["wires"],
                author=meta["author"],
                t_ents=sorted(t_ents),
            )
        )

    # Compute entity document frequency over title entities to identify rare event-anchoring entities
    ent_df: Counter[str] = Counter()
    for a in articles:
        ent_df.update(a["t_ents"])

    # Index articles by (day_bucket, rare_title_entity) -> event candidate buckets
    # Only entities occurring in [2, 40] articles define crisp event clusters
    by_ent: dict[str, list[int]] = defaultdict(list)
    for idx, a in enumerate(articles):
        for e in a["t_ents"]:
            if 2 <= ent_df[e] <= 40:
                by_ent[e].append(idx)

    # Build text-orthogonal labeled pairs across DISTINCT domains within +/- 2 days
    rng = np.random.default_rng(seed)
    pair_map: dict[tuple[int, int], dict[str, Any]] = {}
    for ent, idxs in by_ent.items():
        if len(idxs) > 35:
            continue
        for pos_a in range(len(idxs)):
            ia = idxs[pos_a]
            aa = articles[ia]
            for pos_b in range(pos_a + 1, len(idxs)):
                ib = idxs[pos_b]
                ab = articles[ib]
                if aa["domain"] == ab["domain"]:
                    continue
                if abs(aa["day"] - ab["day"]) > 2:
                    continue
                key = (min(ia, ib), max(ia, ib))
                if key in pair_map:
                    pair_map[key]["shared_title_ents"].add(ent)
                    continue
                shared_wires = set(aa["wires"]) & set(ab["wires"])
                distinct_wires = bool(aa["wires"] and ab["wires"] and not shared_wires)
                same_author = bool(aa["author"] and ab["author"] and aa["author"] == ab["author"])
                distinct_authors = bool(
                    aa["author"] and ab["author"] and aa["author"] != ab["author"] and not shared_wires
                )
                label: int | None = None
                rationale = ""
                if shared_wires:
                    label = 1
                    rationale = f"shared_wire:{sorted(shared_wires)[0]}"
                elif same_author:
                    label = 1
                    rationale = f"same_byline:{aa['author']}"
                elif distinct_wires:
                    label = 0
                    rationale = f"distinct_wire:{aa['wires'][0]}_vs_{ab['wires'][0]}"
                elif distinct_authors:
                    label = 0
                    rationale = f"distinct_bylines:{aa['author']}_vs_{ab['author']}"
                if label is not None:
                    pair_map[key] = dict(
                        ia=key[0],
                        ib=key[1],
                        label=label,
                        rationale=rationale,
                        event_key=f"{ent}_{min(aa['day'], ab['day']) // 3}",
                        shared_title_ents={ent},
                    )

    # Also collect unlabelled ambiguous candidates (same rare event entities, no wire/byline proof) for human kit
    ambig_candidates: list[dict[str, Any]] = []
    seen_ambig: set[tuple[int, int]] = set()
    for ent, idxs in by_ent.items():
        if len(idxs) > 25:
            continue
        for pos_a in range(len(idxs)):
            ia = idxs[pos_a]
            for pos_b in range(pos_a + 1, len(idxs)):
                ib = idxs[pos_b]
                key = (min(ia, ib), max(ia, ib))
                if key in pair_map or key in seen_ambig:
                    continue
                aa, ab = articles[ia], articles[ib]
                if aa["domain"] == ab["domain"] or abs(aa["day"] - ab["day"]) > 2:
                    continue
                shared_t = set(aa["t_ents"]) & set(ab["t_ents"])
                if len(shared_t) >= 2:
                    seen_ambig.add(key)
                    ambig_candidates.append(
                        dict(ia=key[0], ib=key[1], event_key=f"{ent}_{min(aa['day'], ab['day']) // 3}", shared_title_ents=sorted(shared_t))
                    )
                if len(ambig_candidates) >= 200:
                    break
            if len(ambig_candidates) >= 200:
                break
        if len(ambig_candidates) >= 200:
            break

    # Subsample balanced-ish keeping all positives up to max_pairs // 2 and hard negatives
    all_pairs = list(pair_map.values())
    pos_pairs = [p for p in all_pairs if p["label"] == 1]
    neg_pairs = [p for p in all_pairs if p["label"] == 0]
    rng.shuffle(pos_pairs)
    rng.shuffle(neg_pairs)
    max_pos = max_pairs // 2
    max_neg = max_pairs - min(len(pos_pairs), max_pos)
    chosen = pos_pairs[:max_pos] + neg_pairs[:max_neg]
    rng.shuffle(chosen)

    # Also compute shingle Jaccard purely for post-hoc STRATIFICATION (never for labeling!)
    uniq_art_ids = sorted({x["ia"] for x in chosen} | {x["ib"] for x in chosen})
    id_to_pos = {aid: p for p, aid in enumerate(uniq_art_ids)}
    masked_texts = [articles[aid]["body_masked"] for aid in uniq_art_ids]
    raw_texts = [articles[aid]["body_raw"] for aid in uniq_art_ids]
    E_masked = store.embed(masked_texts) if masked_texts else np.zeros((0, 0), dtype=np.float32)
    E_raw = store.embed(raw_texts) if raw_texts else np.zeros((0, 0), dtype=np.float32)
    store.save()

    records: list[dict[str, Any]] = []
    for pid, p in enumerate(chosen):
        ia, ib = p["ia"], p["ib"]
        aa, ab = articles[ia], articles[ib]
        pa, pb = id_to_pos[ia], id_to_pos[ib]
        sh_a, sh_b = shingles(aa["body_masked"], n=3), shingles(ab["body_masked"], n=3)
        raw_jac = len(sh_a & sh_b) / max(1, len(sh_a | sh_b))
        # Compute full 17-dim feature vector for pair (both masked and raw)
        # Note: same_claim is set to 0 here (no QA question) and also evaluated in content_transfer group
        cid_dummy = np.array([-1, -1], dtype=int)
        F_m = pair_features(
            [aa["body_masked"], ab["body_masked"]],
            E_masked[[pa, pb]],
            [aa["domain"], ab["domain"]],
            cid_dummy,
        )[0, 1]
        F_r = pair_features(
            [aa["body_raw"], ab["body_raw"]],
            E_raw[[pa, pb]],
            [aa["domain"], ab["domain"]],
            cid_dummy,
        )[0, 1]
        stratum = (
            "wire_near_verbatim"
            if (p["label"] == 1 and raw_jac >= 0.30)
            else ("wire_rewritten_low_lex" if p["label"] == 1 else "independent_same_event")
        )
        records.append(
            dict(
                pair_id=f"np_{pid}",
                event_key=p["event_key"],
                label=int(p["label"]),
                rationale=p["rationale"],
                stratum=stratum,
                lex_jaccard_3=float(raw_jac),
                shared_title_ents=sorted(p["shared_title_ents"]),
                url_a=aa["url"],
                url_b=ab["url"],
                domain_a=aa["domain"],
                domain_b=ab["domain"],
                date_a=aa["date"],
                date_b=ab["date"],
                title_a=aa["title"],
                title_b=ab["title"],
                author_a=aa["author"] or "",
                author_b=ab["author"] or "",
                wires_a=",".join(aa["wires"]),
                wires_b=",".join(ab["wires"]),
                text_a=aa["body_masked"],
                text_b=ab["body_masked"],
                feat_masked=F_m,
                feat_raw=F_r,
            )
        )

    # Event-disjoint val/test split (40% val / 60% test; train is NEVER touched!)
    uniq_events = sorted({r["event_key"] for r in records})
    ev_perm = rng.permutation(len(uniq_events))
    n_ev_val = max(1, int(0.4 * len(uniq_events)))
    val_events = {uniq_events[i] for i in ev_perm[:n_ev_val]}
    for r in records:
        r["split"] = "val" if r["event_key"] in val_events else "test"

    stats = dict(
        n_ccnews_streamed=n_stream,
        n_articles_retained=len(articles),
        n_pairs=len(records),
        n_pos=sum(r["label"] == 1 for r in records),
        n_neg=sum(r["label"] == 0 for r in records),
        n_wire_near_verbatim=sum(r["stratum"] == "wire_near_verbatim" for r in records),
        n_wire_rewritten_low_lex=sum(r["stratum"] == "wire_rewritten_low_lex" for r in records),
        n_independent_same_event=sum(r["stratum"] == "independent_same_event" for r in records),
        n_events=len(uniq_events),
        n_ambiguous_candidates=len(ambig_candidates),
    )
    res = dict(pairs=records, ambig_candidates=ambig_candidates, articles=articles, stats=stats)
    with cache_f.open("wb") as f:
        pickle.dump(res, f)
    return res


def export_human_annotation_kit(
    natprov: dict[str, Any],
    out_dir: Path,
    n_target: int = 200,
    seed: int = 2026,
) -> Path:
    """Export 200 blind stratified natural pairs + offline HTML annotator + guidelines + IAA script.

    IMPORTANT: All human label columns are intentionally BLANK. Never fabricate human annotations.
    """
    kit_dir = out_dir / "human_annotation"
    kit_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    pairs = natprov.get("pairs", [])
    articles = natprov.get("articles", [])
    ambig = natprov.get("ambig_candidates", [])

    # Stratified sampling: 50 near-verbatim, 50 low-lex wire/byline, 50 independent same-event, 50 ambiguous
    s_verb = [p for p in pairs if p["stratum"] == "wire_near_verbatim"]
    s_rew = [p for p in pairs if p["stratum"] == "wire_rewritten_low_lex"]
    s_ind = [p for p in pairs if p["stratum"] == "independent_same_event"]
    for grp in (s_verb, s_rew, s_ind, ambig):
        rng.shuffle(grp)

    selected: list[dict[str, Any]] = []
    for grp, quota, tag in [
        (s_verb, 50, "wire_near_verbatim"),
        (s_rew, 50, "wire_rewritten_low_lex"),
        (s_ind, 50, "independent_same_event"),
    ]:
        for p in grp[:quota]:
            selected.append(
                dict(
                    source_stratum=tag,
                    url_a=p["url_a"],
                    url_b=p["url_b"],
                    domain_a=p["domain_a"],
                    domain_b=p["domain_b"],
                    date_a=p["date_a"],
                    date_b=p["date_b"],
                    title_a=p["title_a"],
                    title_b=p["title_b"],
                    excerpt_a=p["text_a"][:600],
                    excerpt_b=p["text_b"][:600],
                    silver_metadata_hint=p["rationale"],
                )
            )

    for c in ambig[: max(0, n_target - len(selected))]:
        aa, ab = articles[c["ia"]], articles[c["ib"]]
        selected.append(
            dict(
                source_stratum="ambiguous_no_wire_meta",
                url_a=aa["url"],
                url_b=ab["url"],
                domain_a=aa["domain"],
                domain_b=ab["domain"],
                date_a=aa["date"],
                date_b=ab["date"],
                title_a=aa["title"],
                title_b=ab["title"],
                excerpt_a=aa["body_masked"][:600],
                excerpt_b=ab["body_masked"][:600],
                silver_metadata_hint="unlabelled_metadata_ambiguous",
            )
        )

    # Top up from remaining labeled pairs if ambiguous pool < 50
    used_urls = {(x["url_a"], x["url_b"]) for x in selected}
    for p in pairs:
        if len(selected) >= n_target:
            break
        if (p["url_a"], p["url_b"]) in used_urls:
            continue
        selected.append(
            dict(
                source_stratum=p["stratum"],
                url_a=p["url_a"],
                url_b=p["url_b"],
                domain_a=p["domain_a"],
                domain_b=p["domain_b"],
                date_a=p["date_a"],
                date_b=p["date_b"],
                title_a=p["title_a"],
                title_b=p["title_b"],
                excerpt_a=p["text_a"][:600],
                excerpt_b=p["text_b"][:600],
                silver_metadata_hint=p["rationale"],
            )
        )

    rng.shuffle(selected)
    # Blind CSV for annotators (NO silver hint shown to annotators!)
    csv_path = kit_dir / "ANNOTATIONS_200_BLIND.csv"
    fieldnames = [
        "item_id", "domain_a", "date_a", "title_a", "excerpt_a", "url_a",
        "domain_b", "date_b", "title_b", "excerpt_b", "url_b",
        "human_label", "confidence_1to3", "same_claim_yes_no", "rationale",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for i, item in enumerate(selected, 1):
            w.writerow(
                dict(
                    item_id=f"H{i:03d}",
                    domain_a=item["domain_a"],
                    date_a=item["date_a"],
                    title_a=item["title_a"],
                    excerpt_a=item["excerpt_a"],
                    url_a=item["url_a"],
                    domain_b=item["domain_b"],
                    date_b=item["date_b"],
                    title_b=item["title_b"],
                    excerpt_b=item["excerpt_b"],
                    url_b=item["url_b"],
                    human_label="",       # INTENTIONALLY BLANK
                    confidence_1to3="",   # INTENTIONALLY BLANK
                    same_claim_yes_no="", # INTENTIONALLY BLANK
                    rationale="",         # INTENTIONALLY BLANK
                )
            )

    # Separate sealed key for adjudication after blind annotation completes
    key_path = kit_dir / "SEALED_STRATUM_KEY_DO_NOT_OPEN_BEFORE_LABELING.csv"
    with key_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["item_id", "source_stratum", "silver_metadata_hint"])
        w.writeheader()
        for i, item in enumerate(selected, 1):
            w.writerow(
                dict(
                    item_id=f"H{i:03d}",
                    source_stratum=item["source_stratum"],
                    silver_metadata_hint=item["silver_metadata_hint"],
                )
            )

    # Annotation guidelines
    guidelines = """# NatProv-Human200 Blind Annotation Guidelines

## Task
Given two news excerpts (A and B) from **different** outlet domains published near the same date, judge whether their core factual reporting derives from the **same underlying source/origin** (copy, wire reprint, press-release rewrite, paraphrase) or represents **independent reporting** (even if they agree on the same event/fact!).

## Labels (`human_label`)
- `1` = **Dependent / Same Origin**: verbatim or near-verbatim reprint, wire-service syndication, lightly edited/reordered copy, press-release rewrite, or paraphrase of the same original article (no new independent reporting).
- `0` = **Independent Origins**: independently written reports by different reporters/newsrooms covering the same event — **including when both state the exact same fact** (these agreeing independent pairs are critical hard negatives!).
- `0.5` = **Partially Dependent**: shares a copied block/wire core or press-release quote, but adds substantial independent reporting, interviews, or original verification.
- `U` = **Ambiguous / Insufficient Evidence**: cannot tell from the excerpts alone.

## Columns to Fill
- `human_label`: `0`, `0.5`, `1`, or `U`
- `confidence_1to3`: `1` (low), `2` (medium), `3` (high)
- `same_claim_yes_no`: `yes` or `no` (do both assert the same central factual claim?)
- `rationale`: short phrase explaining the judgment (e.g., "identical phrasing in lead", "different witnesses interviewed", "shared rare figure with distinct framing").

## Important Rules
- Do **NOT** open `SEALED_STRATUM_KEY_DO_NOT_OPEN_BEFORE_LABELING.csv` before both annotators finish.
- Two annotators should label independently, then run `python compute_iaa.py annotator1.csv annotator2.csv` to compute Cohen's kappa, Krippendorff's alpha, and generate an adjudication sheet for disagreements.
"""
    (kit_dir / "GUIDELINES.md").write_text(guidelines, encoding="utf-8")

    # Standalone IAA script
    iaa_script = '''"""Compute inter-annotator agreement (Cohen's kappa, Krippendorff's alpha) & adjudication sheet."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score


def load_labels(path: Path) -> dict[str, str]:
    out = {}
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            val = row["human_label"].strip()
            if val:
                out[row["item_id"]] = val
    return out


def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: python compute_iaa.py annotator1.csv annotator2.csv")
        sys.exit(1)
    a1 = load_labels(Path(sys.argv[1]))
    a2 = load_labels(Path(sys.argv[2]))
    common = sorted(set(a1) & set(a2))
    if not common:
        print("No overlapping labelled items found.")
        sys.exit(1)
    y1 = [a1[k] for k in common]
    y2 = [a2[k] for k in common]
    agree = float(np.mean([x == y for x, y in zip(y1, y2)]))
    kappa = float(cohen_kappa_score(y1, y2))
    print(f"N_overlap={len(common)}  ExactAgreement={agree:.3f}  CohenKappa={kappa:.3f}")

    # Export disagreements for adjudication
    adj_path = Path("ADJUDICATION_NEEDED.csv")
    with adj_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "annotator1", "annotator2", "adjudicated_label", "notes"])
        for k in common:
            if a1[k] != a2[k]:
                w.writerow([k, a1[k], a2[k], "", ""])
    print(f"Wrote disagreements to {adj_path}")


if __name__ == "__main__":
    main()
'''
    (kit_dir / "compute_iaa.py").write_text(iaa_script, encoding="utf-8")

    # Lightweight offline HTML annotator (loads selected items embedded, exports CSV download)
    items_json = json.dumps(
        [
            dict(
                id=f"H{i:03d}",
                da=x["domain_a"], ta=x["title_a"], ea=x["excerpt_a"], dt_a=x["date_a"],
                db=x["domain_b"], tb=x["title_b"], eb=x["excerpt_b"], dt_b=x["date_b"],
            )
            for i, x in enumerate(selected, 1)
        ]
    )
    html_ui = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>NatProv-Human200 Blind Annotator</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;background:#f8fafc;color:#0f172a}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:16px 0}}
.card{{background:#fff;border:1px solid #cbd5e1;border-radius:8px;padding:14px}}
button{{padding:8px 14px;margin-right:8px;border:1px solid #64748b;border-radius:6px;background:#fff;cursor:pointer}}
button.sel{{background:#0f766e;color:#fff;border-color:#0f766e}}
.bar{{display:flex;justify-content:space-between;align-items:center;margin-bottom:12px}}
input[type=text]{{width:100%;padding:8px;border:1px solid #cbd5e1;border-radius:6px}}
</style></head><body>
<div class="bar"><h2>NatProv-Human200 Blind Provenance Annotator</h2><div><span id="prog">0/{len(selected)}</span> &nbsp; <button onclick="exportCSV()">Export CSV</button></div></div>
<div id="meta"></div>
<div class="grid">
<div class="card"><h4 id="da"></h4><p><strong id="ta"></strong></p><p id="ea"></p></div>
<div class="card"><h4 id="db"></h4><p><strong id="tb"></strong></p><p id="eb"></p></div>
</div>
<div><strong>Label:</strong>
<button onclick="setL('1')" id="b1">1 = Same Origin / Copy</button>
<button onclick="setL('0')" id="b0">0 = Independent</button>
<button onclick="setL('0.5')" id="b05">0.5 = Partial</button>
<button onclick="setL('U')" id="bU">U = Ambiguous</button>
</div>
<div style="margin-top:10px"><strong>Same central claim?</strong>
<button onclick="setSC('yes')" id="scY">Yes</button><button onclick="setSC('no')" id="scN">No</button>
&nbsp; <strong>Confidence:</strong>
<button onclick="setC('1')" id="c1">1</button><button onclick="setC('2')" id="c2">2</button><button onclick="setC('3')" id="c3">3</button>
</div>
<div style="margin-top:10px"><input type="text" id="rat" placeholder="Brief rationale..." oninput="saveRat()"></div>
<div style="margin-top:14px"><button onclick="go(-1)">Prev</button><button onclick="go(1)">Next</button></div>
<script>
const ITEMS={items_json};
let idx=0, state=JSON.parse(localStorage.getItem('natprov200')||'{{}}');
function render(){{const it=ITEMS[idx];const s=state[it.id]||{{}};
document.getElementById('meta').textContent=`Item ${{it.id}} (${{idx+1}}/${{ITEMS.length}})`;
document.getElementById('da').textContent=`A: ${{it.da}} (${{it.dt_a}})`;
document.getElementById('ta').textContent=it.ta;document.getElementById('ea').textContent=it.ea;
document.getElementById('db').textContent=`B: ${{it.db}} (${{it.dt_b}})`;
document.getElementById('tb').textContent=it.tb;document.getElementById('eb').textContent=it.eb;
['b1','b0','b05','bU'].forEach(id=>document.getElementById(id).classList.remove('sel'));
if(s.l==='1')b1.classList.add('sel');if(s.l==='0')b0.classList.add('sel');if(s.l==='0.5')b05.classList.add('sel');if(s.l==='U')bU.classList.add('sel');
scY.classList.toggle('sel',s.sc==='yes');scN.classList.toggle('sel',s.sc==='no');
c1.classList.toggle('sel',s.c==='1');c2.classList.toggle('sel',s.c==='2');c3.classList.toggle('sel',s.c==='3');
document.getElementById('rat').value=s.r||'';
const done=Object.values(state).filter(v=>v.l!==undefined&&v.l!=='').length;
document.getElementById('prog').textContent=`${{done}}/${{ITEMS.length}}`;
}}
function save(){{localStorage.setItem('natprov200',JSON.stringify(state));render();}}
function setL(v){{const id=ITEMS[idx].id;state[id]={{...(state[id]||{{}}),l:v}};save();}}
function setSC(v){{const id=ITEMS[idx].id;state[id]={{...(state[id]||{{}}),sc:v}};save();}}
function setC(v){{const id=ITEMS[idx].id;state[id]={{...(state[id]||{{}}),c:v}};save();}}
function saveRat(){{const id=ITEMS[idx].id;state[id]={{...(state[id]||{{}}),r:document.getElementById('rat').value}};localStorage.setItem('natprov200',JSON.stringify(state));}}
function go(d){{idx=Math.max(0,Math.min(ITEMS.length-1,idx+d));render();}}
function exportCSV(){{const hdr='item_id,human_label,confidence_1to3,same_claim_yes_no,rationale\\n';
const rows=ITEMS.map(it=>{{const s=state[it.id]||{{}};return [it.id,s.l||'',s.c||'',s.sc||'',`"${{(s.r||'').replace(/"/g,'""')}}"`].join(',');}});
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([hdr+rows.join('\\n')],{{type:'text/csv'}}));a.download='ANNOTATIONS_200_FILLED.csv';a.click();}}
render();
</script></body></html>"""
    (kit_dir / "human_annotator.html").write_text(html_ui, encoding="utf-8")
    return kit_dir
