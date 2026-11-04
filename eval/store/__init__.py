"""Публичный API пакета ``eval.store``: клиент и lifecycle eval-коллекции.

Подпакет импортирует ``qdrant_client``, поэтому ``eval/__init__.py`` его не
реэкспортирует: offline-импорт ``eval`` остаётся лёгким (REQ-17, TECH-4).
"""

from __future__ import annotations

from eval.store.client import build_eval_client, is_local_client, qdrant_call
from eval.store.collection import (
    DEFAULT_PREFETCH,
    EVAL_COLLECTION_RE,
    EVAL_PREFIX,
    EVAL_RUBQ_RE,
    HNSW_EF_CONSTRUCT,
    HNSW_M,
    CollectionActuals,
    create_eval_collection,
    delete_eval_collections,
    ensure_eval_collection,
    ensure_payload_indexes,
    eval_collection_name,
    read_collection_actuals,
    require_eval_name,
    rubq_collection_name,
    verify_eval_collection,
)
from eval.store.index import IndexRun, index_corpus, load_chunks
from eval.store.isolation import (
    RAG_DEV_COLLECTION,
    collection_counts,
    collection_point_count,
    rag_dev_count,
)
from eval.store.stack import build_eval_stack

__all__ = [
    "DEFAULT_PREFETCH",
    "EVAL_COLLECTION_RE",
    "EVAL_PREFIX",
    "EVAL_RUBQ_RE",
    "HNSW_EF_CONSTRUCT",
    "HNSW_M",
    "RAG_DEV_COLLECTION",
    "CollectionActuals",
    "IndexRun",
    "build_eval_client",
    "build_eval_stack",
    "collection_counts",
    "collection_point_count",
    "create_eval_collection",
    "delete_eval_collections",
    "ensure_eval_collection",
    "ensure_payload_indexes",
    "eval_collection_name",
    "index_corpus",
    "is_local_client",
    "load_chunks",
    "qdrant_call",
    "rag_dev_count",
    "read_collection_actuals",
    "require_eval_name",
    "rubq_collection_name",
    "verify_eval_collection",
]
