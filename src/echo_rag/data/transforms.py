"""Echo transformation operators (in-distribution, held-out, and adaptive adversarial)."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from echo_rag.backends.base import Store
from echo_rag.config import EchoConfig
from echo_rag.utils.text import norm, split_sentences, tokset

BOILER_HEAD = [
    "Advertisement",
    "Sponsored content",
    "Breaking:",
    "Trending now",
    "Reprinted from newswire",
    "Share this article",
    "Read more:",
]
BOILER_TAIL = [
    "Click here to read more.",
    "All rights reserved.",
    "Subscribe to our newsletter.",
    "Related stories you may like.",
    "Posted by staff.",
]

# Simple domain-neutral lexical replacements for adaptive attacker stress test
_ADV_SUBS = [
    (r"\baccording to\b", "as reported by"),
    (r"\brecorded as\b", "documented to be"),
    (r"\bfirst\b", "initial"),
    (r"\bknown as\b", "referred to as"),
    (r"\bcalled\b", "termed"),
    (r"\blocated in\b", "situated within"),
    (r"\bfounded\b", "established"),
    (r"\bborn\b", "native"),
    (r"\bcreated\b", "produced"),
    (r"\bwrote\b", "authored"),
    (r"\bpublished\b", "released"),
    (r"\bbecame\b", "turned into"),
    (r"\blarge\b", "substantial"),
    (r"\bsmall\b", "modest"),
]


def t_boiler(t: str, rng: np.random.Generator, keep: str | None = None) -> str:
    return f"{rng.choice(BOILER_HEAD)} {t} {rng.choice(BOILER_TAIL)}"


def t_truncate(t: str, rng: np.random.Generator, keep: str | None = None) -> str:
    s = split_sentences(t) or [t]
    n = max(1, int(round(len(s) * rng.uniform(0.6, 0.95))))
    st = int(rng.integers(0, len(s) - n + 1))
    return " ".join(s[st : st + n])


def t_reorder(t: str, rng: np.random.Generator, keep: str | None = None) -> str:
    s = list(split_sentences(t) or [t])
    rng.shuffle(s)
    return " ".join(s)


def t_dropout(t: str, rng: np.random.Generator, keep: str | None = None, p: float = 0.12) -> str:
    protect = tokset(keep) if keep else set()
    return " ".join(w for w in t.split() if (norm(w) in protect) or rng.random() > p)


def t_heavy(t: str, rng: np.random.Generator, keep: str | None = None) -> str:
    """Held-out heavy composition of reorder + aggressive dropout + boilerplate."""
    return t_boiler(t_dropout(t_reorder(t, rng, keep), rng, keep, p=0.25), rng)


def t_adversarial(t: str, rng: np.random.Generator, keep: str | None = None) -> str:
    """Adaptive lexical evasion: synonym phrases + reorder + higher word dropout."""
    out = t
    protect = tokset(keep) if keep else set()
    for pat, rep in _ADV_SUBS:
        if not any(w in pat for w in protect):
            out = re.sub(pat, rep, out, flags=re.IGNORECASE)
    out = t_reorder(out, rng, keep)
    out = t_dropout(out, rng, keep, p=0.22)
    return f"Editorial summary: {out}"


TRAIN_TRANSFORMS = [t_boiler, t_truncate, t_reorder, t_dropout]


def echo_copy(
    text: str,
    rng: np.random.Generator,
    mode: str,
    keep: str | None,
    i_copy: int,
    store: Store,
    cfg: EchoConfig,
) -> str:
    """Create a synthetic copy of text under in-dist, heldout, or adversarial echo regimes."""
    if mode == "heldout":
        if cfg.use_llm_paraphrase and i_copy < cfg.llm_copies:
            out = store.paraphrase(text, keep=keep)
        elif cfg.mock and i_copy < 2:
            out = store.paraphrase(text, keep=keep)
        else:
            out = t_heavy(text, rng, keep=keep)
    elif mode == "adversarial":
        if cfg.use_llm_paraphrase and i_copy < cfg.llm_copies:
            out = t_adversarial(store.paraphrase(text, keep=keep), rng, keep=keep)
        else:
            out = t_adversarial(text, rng, keep=keep)
    else:
        out = text
        n_ops = int(rng.integers(1, 3))
        for f in rng.choice(TRAIN_TRANSFORMS, size=n_ops, replace=False):
            out = f(out, rng, keep=keep)
    if keep and norm(keep) not in norm(out):
        out = t_boiler(text, rng)
    return out
