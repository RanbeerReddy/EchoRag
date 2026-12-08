"""Text normalization, shingling, MinHash, windowing, and claim canonicalization."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from difflib import SequenceMatcher
from typing import Sequence

import numpy as np

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9 ]")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

# Precomputed deterministic seeds for 64-perm MinHash
_MINHASH_SEEDS = np.arange(1, 65, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)


def sha1_hex(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def stable_hash_int(s: object) -> int:
    return int(hashlib.md5(str(s).encode("utf-8")).hexdigest()[:8], 16)


def norm(s: str) -> str:
    """Normalize text for answer/claim comparison (lowercase, strip articles/punctuation)."""
    s = s.lower()
    s = _ARTICLES_RE.sub(" ", s)
    s = _NON_ALNUM_RE.sub(" ", s)
    return " ".join(s.split())


def tokset(s: str) -> set[str]:
    return set(norm(s).split())


def contains_ans(text: str, aliases: Sequence[str]) -> bool:
    """Return True if any normalized alias appears as a whole-token phrase in text."""
    t = f" {norm(text)} "
    for a in aliases:
        na = norm(a) if a != a.lower() or not a.isalnum() else a
        if len(na) >= 2 and f" {na} " in t:
            return True
    return False


def same_claim_str(a: str, b: str) -> bool:
    """Check whether two extracted claim strings denote the same claim.

    Handles exact normalized equality, safe token-subset containment (guarding against
    single-token subsumption of much longer multi-word claims such as 'May' vs 'May 1994'
    or '10' vs '10 million'), and high character similarity for minor inflection variants.
    """
    na, nb = norm(a), norm(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    A, B = set(na.split()), set(nb.split())
    if not A or not B:
        return False
    min_len, max_len = min(len(A), len(B)), max(len(A), len(B))
    if A <= B or B <= A:
        # Guard against short-token false merges like "may" in "may 1994" or "10" in "10 million"
        if min_len == 1 and max_len >= 2:
            # Allow only if the extra tokens are pure descriptors? Safer: require >= 0.5 overlap
            # unless the shorter string is long (>= 6 chars) and digits match identically.
            return False
        if min_len / max_len >= 0.5:
            return True
    # High character similarity for minor singular/plural or spelling variants
    if min(len(na), len(nb)) >= 5 and SequenceMatcher(None, na, nb).ratio() >= 0.88:
        return True
    return False


def is_correct_claim(claim: str, aliases: Sequence[str]) -> bool:
    return any(same_claim_str(claim, a) for a in aliases if a)


def split_sentences(text: str) -> list[str]:
    return [x for x in _SENT_SPLIT_RE.split(text.strip()) if len(x.split()) >= 4]


def make_windows(
    text: str,
    max_windows: int,
    win: int = 3,
    stride: int = 2,
    max_words: int = 110,
) -> list[str]:
    """Slice a document into overlapping 3-sentence windows capped at max_words."""
    sents = split_sentences(text[:30000])
    out: list[str] = []
    for i in range(0, max(1, len(sents) - win + 1), stride):
        w = " ".join(" ".join(sents[i : i + win]).split()[:max_words])
        if len(w.split()) >= 10:
            out.append(w)
        if len(out) >= max_windows:
            break
    return out


def canon_claims(raws: Sequence[str]) -> tuple[np.ndarray, list[str], list[str]]:
    """Map raw claim strings to canonical claim IDs (-1 for empty/unanswerable)."""
    ids: list[int] = []
    reps: list[str] = []
    surf: list[Counter[str]] = []
    for r in raws:
        if not norm(r):
            ids.append(-1)
            continue
        hit = next((k for k, rep in enumerate(reps) if same_claim_str(r, rep)), -1)
        if hit < 0:
            reps.append(r)
            surf.append(Counter())
            hit = len(reps) - 1
        surf[hit][r] += 1
        ids.append(hit)
    surfaces = [s.most_common(1)[0][0] for s in surf]
    return np.array(ids, dtype=int), surfaces, reps


def shingles(text: str, n: int = 3) -> set[str]:
    tk = norm(text).split()
    if not tk:
        return set()
    if len(tk) < n:
        return {" ".join(tk)}
    return {" ".join(tk[i : i + n]) for i in range(len(tk) - n + 1)}


def minhash_signature(shingle_set: set[str], num_perm: int = 64) -> np.ndarray:
    """Compute a deterministic MinHash signature over a set of shingles."""
    if not shingle_set:
        return np.zeros(num_perm, dtype=np.uint64)
    base_hashes = np.array(
        [int(hashlib.blake2b(s.encode("utf-8"), digest_size=8).hexdigest(), 16) for s in shingle_set],
        dtype=np.uint64,
    )
    seeds = _MINHASH_SEEDS[:num_perm][:, None]
    permuted = (base_hashes[None, :] ^ seeds) * np.uint64(0xBF58476D1CE4E5B9)
    return permuted.min(axis=1)


def longest_common_word_span(a: str, b: str) -> float:
    """Normalized length of longest contiguous shared word sequence between two passages."""
    wa = norm(a).split()
    wb = norm(b).split()
    if not wa or not wb:
        return 0.0
    sm = SequenceMatcher(None, wa, wb, autojunk=False)
    match = sm.find_longest_match(0, len(wa), 0, len(wb))
    return float(match.size) / max(1, min(len(wa), len(wb)))
