"""Реестр моделей: манифест, resolver и local-only адаптеры (REQ-M1…M10).

Импорт пакета лёгкий: ML-стек (``torch``/``transformers``) и клиенты
хранилищ загружаются только при создании/использовании конкретного
провайдера.
"""

from __future__ import annotations

from .config import DEFAULT_RERANK_INSTRUCTION, ModelRuntimeSettings
from .dense_hf import HFDenseEmbedding
from .fingerprint import (
    remote_code_fingerprint,
    sha256_file,
    snapshot_dir,
    weights_fingerprint,
)
from .manifest import (
    DEFAULT_MANIFEST_PATH,
    ModelEntry,
    ModelManifest,
    entry_available,
    load_manifest,
    manifest_path,
)
from .rerank_qwen3 import Qwen3Reranker
from .resolver import ModelResolver
from .sparse_milco import MilcoSparseEncoder
from .sparse_opensearch import LexicalSparseEncoder, OpenSearchSparseEncoder
from .stubs import StubDenseEmbedding, StubReranker, StubSparseEncoder

__all__ = [
    "DEFAULT_MANIFEST_PATH",
    "DEFAULT_RERANK_INSTRUCTION",
    "HFDenseEmbedding",
    "LexicalSparseEncoder",
    "MilcoSparseEncoder",
    "ModelEntry",
    "ModelManifest",
    "ModelResolver",
    "ModelRuntimeSettings",
    "OpenSearchSparseEncoder",
    "Qwen3Reranker",
    "StubDenseEmbedding",
    "StubReranker",
    "StubSparseEncoder",
    "entry_available",
    "load_manifest",
    "manifest_path",
    "remote_code_fingerprint",
    "sha256_file",
    "snapshot_dir",
    "weights_fingerprint",
]
