"""ECHO-RAG: Dependence-Aware Evidence Fusion and Independence-Seeking Retrieval."""

import os

# Avoid Windows OpenMP duplicate-runtime abort and hf_xet CDN stalls.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

__version__ = "0.2.0"
