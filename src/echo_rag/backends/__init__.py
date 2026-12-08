"""Model backends (HuggingFace GPU/CPU and offline mock) with persistent caching."""

from echo_rag.backends.base import Backend, Store
from echo_rag.backends.mock import MockBackend, MockLLM

__all__ = ["Backend", "Store", "MockBackend", "MockLLM"]
