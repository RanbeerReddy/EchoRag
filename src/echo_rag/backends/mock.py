"""Offline deterministic mock backend for unit tests and CI code-path smoke verification."""

from __future__ import annotations

import re
from collections import Counter
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

_RECORDED_RE = re.compile(r"(?:recorded|noted|listed|logged|documented) as ([A-Za-z0-9]+)")
_DIGEST_CLAIM_RE = re.compile(r"Claim: (.+?) \|")


class MockLLM:
    """Heuristic reader that exercises prompt plumbing in mock mode only."""

    def chat(self, prompts: Sequence[str], max_new_tokens: int = 24, bs: int = 2) -> list[str]:
        out: list[str] = []
        for p in prompts:
            m = _DIGEST_CLAIM_RE.search(p)
            if m:
                out.append(m.group(1))
                continue
            counts = Counter(_RECORDED_RE.findall(p))
            out.append(counts.most_common(1)[0][0] if counts else "Unsure")
        return out


class MockBackend:
    """Offline stand-in used ONLY to test code paths. Never report paper metrics from it."""

    name = "mock"

    def __init__(self) -> None:
        self.hv = HashingVectorizer(
            n_features=1024,
            analyzer="char_wb",
            ngram_range=(3, 4),
            alternate_sign=False,
            norm="l2",
        )
        self._llm = MockLLM()

    def embed(self, texts: Sequence[str], bs: int = 128) -> np.ndarray:
        return self.hv.transform(list(texts)).toarray().astype(np.float32)

    def extract(self, qs: Sequence[str], ctxs: Sequence[str], bs: int = 32) -> list[tuple[str, float]]:
        out: list[tuple[str, float]] = []
        for c in ctxs:
            m = _RECORDED_RE.search(c)
            out.append((m.group(1), 0.9) if m else ("", 0.0))
        return out

    def paraphrase(self, text: str, keep: str | None = None, style: str = "paraphrase") -> str:
        if style == "summary":
            out = re.sub(r"\brecorded as\b", "documented as", text)
            return "Summary: " + " ".join(out.split()[:25])
        if style == "roundtrip":
            out = re.sub(r"\brecorded as\b", "logged as", text)
            out = re.sub(r"\barchive\b", "registry", out)
            return "Translated note: " + out
        out = re.sub(r"\brecorded as\b", "noted as", text)
        out = re.sub(r"\barchive\b", "chronicle", out)
        return out

    def llm(self) -> MockLLM:
        return self._llm
