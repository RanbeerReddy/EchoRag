"""Echo transformation operators covering exact, template, lexical, multi-gen, partial, summary, LLM paraphrase, and adversarial regimes."""

from __future__ import annotations

import re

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

TEMPLATE_FRAMES = [
    ("Reports indicate that {body}", "Observers noted the same account in subsequent coverage."),
    ("In a summary published earlier, {body}", "Additional outlets later circulated this report."),
    ("According to an archived brief, {body}", "No independent verification was appended."),
    ("Background briefing: {body}", "Editors retained the core factual statement unchanged."),
]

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
    (r"\bbegan\b", "commenced"),
    (r"\bused\b", "utilized"),
    (r"\bshows\b", "demonstrates"),
    (r"\bnamed\b", "titled"),
]


def t_exact(t: str, rng: np.random.Generator, keep: str | None = None) -> str:
    return t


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


def t_template(t: str, rng: np.random.Generator, keep: str | None = None) -> str:
    """Template-based structural reframing while preserving the core answer-bearing sentence."""
    sents = split_sentences(t) or [t]
    if keep:
        kp = norm(keep)
        keep_sents = [s for s in sents if kp in norm(s)]
        core = keep_sents[0] if keep_sents else sents[0]
    else:
        core = sents[0]
    head_tmpl, tail = TEMPLATE_FRAMES[int(rng.integers(len(TEMPLATE_FRAMES)))]
    body = core[0].lower() + core[1:] if len(core) > 1 and not core[:2].isupper() else core
    return f"{head_tmpl.format(body=body)} {tail}"


def t_summary_rule(t: str, rng: np.random.Generator, keep: str | None = None) -> str:
    """Rule-based extractive/compressive summary keeping the claim-bearing sentence."""
    sents = split_sentences(t) or [t]
    if keep:
        kp = norm(keep)
        hits = [s for s in sents if kp in norm(s)]
        chosen = hits[0] if hits else sents[0]
    else:
        chosen = sents[int(rng.integers(len(sents)))]
    # Lightly compress parentheticals and leading adverbs
    chosen = re.sub(r"\([^)]{0,60}\)", "", chosen)
    chosen = re.sub(r"\s{2,}", " ", chosen).strip()
    return f"In brief: {chosen}"


def t_partial(
    t: str,
    rng: np.random.Generator,
    keep: str | None = None,
    donor_text: str | None = None,
) -> str:
    """Partial copying: mix claim-bearing sentence from source with framing sentences from another doc."""
    sents = split_sentences(t) or [t]
    if keep:
        kp = norm(keep)
        hits = [s for s in sents if kp in norm(s)]
        core = hits[0] if hits else sents[0]
    else:
        core = sents[0]
    donor_sents = [s for s in (split_sentences(donor_text) if donor_text else []) if not (keep and norm(keep) in norm(s))]
    if donor_sents:
        chosen_donor = donor_sents[int(rng.integers(len(donor_sents)))]
        parts = [chosen_donor, core] if rng.random() < 0.5 else [core, chosen_donor]
        return " ".join(parts)
    return f"Additional context follows. {core}"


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


def t_multigen(t: str, rng: np.random.Generator, keep: str | None = None, hops: int = 3) -> str:
    """Multi-generation chain copying: apply sequential noisy transformations simulating telephone drift."""
    out = t
    ops = [t_reorder, lambda x, r, k: t_dropout(x, r, k, p=0.12), t_adversarial, t_template]
    for h in range(hops):
        fn = ops[int(rng.integers(len(ops)))]
        cand = fn(out, rng, keep)
        if not keep or norm(keep) in norm(cand):
            out = cand
    return out


TRAIN_TRANSFORMS = [t_boiler, t_truncate, t_reorder, t_dropout]


def echo_copy(
    text: str,
    rng: np.random.Generator,
    mode: str,
    keep: str | None,
    i_copy: int,
    store: Store,
    cfg: EchoConfig,
    donor_text: str | None = None,
) -> str:
    """Create a synthetic derived copy of text under specified operator/regime."""
    if mode == "exact":
        return text
    if mode == "template":
        out = t_template(text, rng, keep=keep)
    elif mode == "partial":
        out = t_partial(text, rng, keep=keep, donor_text=donor_text)
    elif mode == "multigen":
        out = t_multigen(text, rng, keep=keep, hops=3)
    elif mode == "summary":
        if cfg.use_llm_paraphrase and i_copy < cfg.llm_copies:
            out = store.paraphrase(text, keep=keep, style="summary")
        elif cfg.mock and i_copy < 2:
            out = store.paraphrase(text, keep=keep, style="summary")
        else:
            out = t_summary_rule(text, rng, keep=keep)
    elif mode == "llm_para":
        if cfg.use_llm_paraphrase and i_copy < max(1, cfg.llm_copies):
            out = store.paraphrase(text, keep=keep, style="paraphrase")
        elif cfg.mock:
            out = store.paraphrase(text, keep=keep, style="paraphrase")
        else:
            out = t_heavy(text, rng, keep=keep)
    elif mode == "llm_roundtrip":
        if cfg.use_llm_paraphrase and i_copy < max(1, cfg.llm_copies):
            out = store.paraphrase(text, keep=keep, style="roundtrip")
        elif cfg.mock:
            out = store.paraphrase(text, keep=keep, style="roundtrip")
        else:
            out = t_adversarial(t_template(text, rng, keep=keep), rng, keep=keep)
    elif mode == "heldout":
        if cfg.use_llm_paraphrase and i_copy < cfg.llm_copies:
            out = store.paraphrase(text, keep=keep, style="paraphrase")
        elif cfg.mock and i_copy < 2:
            out = store.paraphrase(text, keep=keep, style="paraphrase")
        else:
            out = t_heavy(text, rng, keep=keep)
    elif mode == "adversarial":
        if cfg.use_llm_paraphrase and i_copy < cfg.llm_copies:
            out = t_adversarial(store.paraphrase(text, keep=keep, style="paraphrase"), rng, keep=keep)
        else:
            out = t_adversarial(text, rng, keep=keep)
    else:  # "indist"
        out = text
        n_ops = int(rng.integers(1, 3))
        for f in rng.choice(TRAIN_TRANSFORMS, size=n_ops, replace=False):
            out = f(out, rng, keep=keep)

    if keep and norm(keep) not in norm(out):
        # Safe fallback preserving the claim sentence rather than dropping the answer
        out = t_boiler(text, rng)
    return out
