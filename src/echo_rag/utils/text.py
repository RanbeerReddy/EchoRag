"""Text normalization, shingling, MinHash, structural/entity features, QA metrics, and retrieval helpers."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from difflib import SequenceMatcher
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9 ]")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_TOKEN_PUNCT_RE = re.compile(r"[a-zA-Z0-9]+|[^\s\w]")
_QUOTE_RE = re.compile(r'["“]([^"”]{12,240})["”]')
_NUMBER_RE = re.compile(r"\b(?:\$?\d{1,3}(?:,\d{3})+|\$?\d+(?:\.\d+)?%?)\b")
_PROPER_NOUN_RE = re.compile(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*|[A-Z]{2,}(?:\s+[A-Z]{2,})*)\b")

# Precomputed deterministic seeds for 64-perm MinHash
_MINHASH_SEEDS = np.arange(1, 65, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)

# Function-word set for masked-skeleton fingerprinting (Zhou et al., EMNLP 2026 Algorithm 2)
_FUNCTION_WORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "while",
        "as", "at", "by", "for", "from", "in", "into", "of", "on", "onto", "to", "with",
        "without", "over", "under", "about", "above", "below", "between", "through",
        "during", "before", "after", "against", "among", "around", "across", "near",
        "is", "are", "was", "were", "be", "been", "being", "am", "do", "does", "did",
        "have", "has", "had", "will", "would", "shall", "should", "can", "could",
        "may", "might", "must", "that", "which", "who", "whom", "whose", "where",
        "what", "this", "these", "those", "it", "its", "he", "him", "his", "she",
        "her", "hers", "they", "them", "their", "we", "us", "our", "you", "your",
        "not", "no", "nor", "so", "than", "too", "very", "also", "just", "only",
        "both", "each", "either", "neither", "all", "any", "some", "such", "more",
        "most", "other", "another", "there", "here", "how", "why", "because", "although",
        "though", "unless", "until", "since", "whether", "however", "therefore",
        "according", "said", "says", "told", "reported",
    }
)

_STOP_PROPER = frozenset(
    {
        "The", "A", "An", "In", "On", "At", "To", "For", "From", "By", "With",
        "And", "Or", "But", "If", "As", "It", "He", "She", "They", "We", "You",
        "This", "That", "These", "Those", "There", "Here", "When", "Where", "Who",
        "What", "Which", "Why", "How", "His", "Her", "Their", "Our", "Its",
        "Breaking", "Advertisement", "Sponsored", "Trending", "Editorial", "Reprinted",
        "Share", "Read", "Click", "Posted", "Related", "Subscribe", "All",
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
        "January", "February", "March", "April", "May", "June", "July", "August",
        "September", "October", "November", "December",
    }
)

_WIRE_CUE_RE = re.compile(
    r"\b(?:"
    r"associated press|\(ap\)|reuters|agence france-presse|\bafp\b|united press international|\bupi\b|"
    r"pr newswire|business wire|globe ?newswire|accesswire|cision|"
    r"reprinted from|syndicated (?:by|from)|originally (?:published|appeared)|"
    r"courtesy of|wire service|newswire|press release|special to the|staff report(?:er|s)?"
    r")\b",
    re.IGNORECASE,
)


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


def exact_match(pred: str, aliases: Sequence[str]) -> float:
    """Standard normalized Exact Match against a list of gold answer aliases."""
    np_ = norm(pred)
    if not np_:
        return 0.0
    return float(any(np_ == norm(a) for a in aliases if norm(a)))


def token_f1(pred: str, aliases: Sequence[str]) -> float:
    """Max token-level F1 score against gold answer aliases."""
    pt = norm(pred).split()
    if not pt:
        return 0.0
    pc = Counter(pt)
    best = 0.0
    for a in aliases:
        at = norm(a).split()
        if not at:
            continue
        common = sum((pc & Counter(at)).values())
        if common == 0:
            continue
        prec = common / len(pt)
        rec = common / len(at)
        best = max(best, 2.0 * prec * rec / (prec + rec))
    return float(best)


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
        if min_len == 1 and max_len >= 2:
            return False
        if min_len / max_len >= 0.5:
            return True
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


def masked_skeleton_shingles(text: str, n: int = 4) -> set[str]:
    """Build masked writing-skeleton n-grams (Zhou et al., EMNLP 2026 Algorithm 2).

    Retains function words and punctuation; replaces content tokens with '#',
    collapses consecutive '#' tokens, and returns word/symbol n-grams.
    """
    raw_tokens = _TOKEN_PUNCT_RE.findall(text.lower())
    skel: list[str] = []
    for tok in raw_tokens:
        if tok.isalnum():
            if tok in _FUNCTION_WORDS:
                skel.append(tok)
            else:
                if not skel or skel[-1] != "#":
                    skel.append("#")
        else:
            skel.append(tok)
    if not skel:
        return set()
    if len(skel) < n:
        return {" ".join(skel)}
    return {" ".join(skel[i : i + n]) for i in range(len(skel) - n + 1)}


def masked_skeleton_jaccard(a: str, b: str, n: int = 4) -> float:
    sa, sb = masked_skeleton_shingles(a, n=n), masked_skeleton_shingles(b, n=n)
    if not sa and not sb:
        return 0.0
    return float(len(sa & sb)) / max(1, len(sa | sb))


def extract_numbers(text: str) -> set[str]:
    """Extract normalized numeric tokens (years, figures, percentages, currencies)."""
    return {re.sub(r"[,$]", "", m.group(0)) for m in _NUMBER_RE.finditer(text)}


def extract_entities(text: str) -> set[str]:
    """Rule-based proper-noun + numeric entity extractor (dependency-free).

    Matches the deterministic fallback described in Metales et al. (2026, arXiv:2611.09203 §6).
    """
    ents: set[str] = set()
    for m in _PROPER_NOUN_RE.finditer(text):
        phrase = m.group(0).strip()
        if phrase in _STOP_PROPER or len(phrase) < 2:
            continue
        ents.add(phrase.lower())
    ents.update(extract_numbers(text))
    return ents


def extract_quotes(text: str) -> set[str]:
    """Extract normalized quoted substrings (>=12 chars)."""
    return {norm(m.group(1)) for m in _QUOTE_RE.finditer(text) if len(norm(m.group(1)).split()) >= 3}


def entity_novelty_pair(ents_a: set[str], ents_b: set[str]) -> float:
    """Symmetric entity-novelty score: min directional share of entities absent from the other.

    Low values (~0) indicate one passage introduces few new entities/numbers relative to the other,
    consistent with a paraphrase/copy (Metales et al., 2026, arXiv:2611.09203).
    Returns 1.0 when either set is empty (conservative: do not flag as copy without entity evidence).
    """
    if not ents_a or not ents_b:
        return 1.0
    nov_a = len(ents_a - ents_b) / max(1, len(ents_a))
    nov_b = len(ents_b - ents_a) / max(1, len(ents_b))
    return float(min(nov_a, nov_b))


def has_wire_cue(text: str) -> bool:
    """Return True if passage contains an explicit wire/syndication/press-release cue."""
    return bool(_WIRE_CUE_RE.search(text))


def tfidf_cosine_matrix(texts: Sequence[str]) -> np.ndarray:
    """Compute pairwise TF-IDF (1-2 gram) cosine similarity matrix for a candidate pool."""
    M = len(texts)
    if M == 0:
        return np.zeros((0, 0), dtype=np.float32)
    if M == 1:
        return np.ones((1, 1), dtype=np.float32)
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        X = vec.fit_transform(list(texts))
        S = (X @ X.T).toarray().astype(np.float32)
        return np.clip(S, 0.0, 1.0)
    except ValueError:
        return np.eye(M, dtype=np.float32)


def rare_token_overlap_matrix(texts: Sequence[str]) -> np.ndarray:
    """Symmetric IDF-weighted shared-token overlap (proxy for shared rare details/errors).

    Implements the qualitative intuition of Dong et al. (2009): sharing tokens that appear
    rarely across the candidate pool provides stronger evidence of copying than sharing common words.
    """
    M = len(texts)
    out = np.zeros((M, M), dtype=np.float32)
    if M < 2:
        return out
    tok_sets = [tokset(t) - _FUNCTION_WORDS for t in texts]
    df: Counter[str] = Counter()
    for s in tok_sets:
        df.update(s)
    idf = {w: math.log((M + 1.0) / (c + 1.0)) + 1.0 for w, c in df.items()}
    # Ignore tokens appearing in >60% of passages (query/topic background terms)
    rare_cutoff = max(2, int(math.floor(0.6 * M)))
    for i in range(M):
        for j in range(i + 1, M):
            shared = tok_sets[i] & tok_sets[j]
            rare_w = sum(idf[w] for w in shared if df[w] <= rare_cutoff)
            denom = math.sqrt(
                max(1e-6, sum(idf[w] for w in tok_sets[i] if df[w] <= rare_cutoff))
                * max(1e-6, sum(idf[w] for w in tok_sets[j] if df[w] <= rare_cutoff))
            )
            val = float(np.clip(rare_w / denom, 0.0, 1.0)) if denom > 1e-5 else 0.0
            out[i, j] = out[j, i] = val
    return out


def bm25_rank_scores(query: str, texts: Sequence[str]) -> np.ndarray:
    """Return BM25 Okapi relevance scores for query against candidate texts."""
    if not texts:
        return np.zeros((0,), dtype=np.float32)
    corpus = [norm(t).split() or ["empty"] for t in texts]
    q_tok = norm(query).split() or ["empty"]
    try:
        from rank_bm25 import BM25Okapi

        bm25 = BM25Okapi(corpus)
        return np.asarray(bm25.get_scores(q_tok), dtype=np.float32)
    except Exception:
        # Simple pure-Python BM25 fallback if rank_bm25 is unavailable
        N = len(corpus)
        avgdl = sum(len(d) for d in corpus) / max(1, N)
        df = Counter(w for d in corpus for w in set(d))
        k1, b = 1.5, 0.75
        scores = np.zeros(N, dtype=np.float32)
        for i, d in enumerate(corpus):
            tf = Counter(d)
            dl = len(d)
            s = 0.0
            for t in q_tok:
                if tf[t] == 0:
                    continue
                idf = math.log((N - df[t] + 0.5) / (df[t] + 0.5) + 1.0)
                s += idf * (tf[t] * (k1 + 1.0)) / (tf[t] + k1 * (1.0 - b + b * dl / max(1e-6, avgdl)))
            scores[i] = s
        return scores
