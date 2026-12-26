"""Backend interface and persistent content-addressed cache."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from echo_rag.utils.text import sha1_hex


class LLMClient(Protocol):
    def chat(self, prompts: Sequence[str], max_new_tokens: int = 24, bs: int = 2) -> list[str]: ...


class Backend(Protocol):
    name: str

    def embed(self, texts: Sequence[str], bs: int = 128) -> np.ndarray: ...

    def extract(self, qs: Sequence[str], ctxs: Sequence[str], bs: int = 32) -> list[tuple[str, float]]: ...

    def paraphrase(self, text: str, keep: str | None = None, style: str = "paraphrase") -> str: ...

    def llm(self) -> LLMClient: ...


class Store:
    """Content-addressed memory + optional disk cache for embeddings, extractions, and paraphrases."""

    def __init__(self, backend: Backend, cache_dir: str | Path | None = None):
        self.b = backend
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.emb: dict[str, np.ndarray] = {}
        self.ext: dict[str, tuple[str, float]] = {}
        self.para: dict[str, str] = {}
        self._dirty = False
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self._load()

    def _cache_file(self, name: str) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"store_{self.b.name}_{name}.pkl"

    def _load(self) -> None:
        for attr, fname in (("emb", "emb"), ("ext", "ext"), ("para", "para")):
            p = self._cache_file(fname)
            if p is not None and p.exists():
                try:
                    with p.open("rb") as f:
                        setattr(self, attr, pickle.load(f))
                except Exception:
                    setattr(self, attr, {})

    def save(self) -> None:
        if self.cache_dir is None or not self._dirty:
            return
        for attr, fname in (("emb", "emb"), ("ext", "ext"), ("para", "para")):
            p = self._cache_file(fname)
            if p is not None:
                with p.open("wb") as f:
                    pickle.dump(getattr(self, attr), f)
        self._dirty = False

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        keys = [sha1_hex(t) for t in texts]
        miss = {k: t for k, t in zip(keys, texts) if k not in self.emb}
        if miss:
            vecs = self.b.embed(list(miss.values()))
            for k, e in zip(miss, vecs):
                self.emb[k] = e
            self._dirty = True
        return np.stack([self.emb[k] for k in keys])

    def extract(self, question: str, texts: Sequence[str]) -> list[tuple[str, float]]:
        if not texts:
            return []
        keys = [sha1_hex(f"{question}||{t}") for t in texts]
        miss = {k: t for k, t in zip(keys, texts) if k not in self.ext}
        if miss:
            res = self.b.extract([question] * len(miss), list(miss.values()))
            for k, r in zip(miss, res):
                self.ext[k] = r
            self._dirty = True
        return [self.ext[k] for k in keys]

    def paraphrase(self, text: str, keep: str | None = None, style: str = "paraphrase") -> str:
        key = sha1_hex(f"{style}||{keep or ''}||{text}")
        if key not in self.para:
            try:
                self.para[key] = self.b.paraphrase(text, keep=keep, style=style)
            except TypeError:
                self.para[key] = self.b.paraphrase(text, keep=keep)
            self._dirty = True
        return self.para[key]
