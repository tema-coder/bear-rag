"""Тонкий ре-экспорт офлайн-доступа к BPE ``tiktoken``.

Реализация живёт в архитектурно нейтральном
:mod:`rag_parser.core.tokenization` (M-02): её используют и чанкеры, и
``infrastructure/sparse/lexical.py``. Этот модуль сохранён для обратной
совместимости импортов ``rag_parser.chunkers.tokenization``.
"""

from rag_parser.core.tokenization import (
    ENCODING_URLS,
    VENDORED_CACHE_DIR,
    VENDORED_SHA256,
    encoding_cache_dir,
    encoding_cache_path,
    ensure_encoding,
    find_cached_encoding,
)

__all__ = [
    "ENCODING_URLS",
    "VENDORED_CACHE_DIR",
    "VENDORED_SHA256",
    "encoding_cache_dir",
    "encoding_cache_path",
    "ensure_encoding",
    "find_cached_encoding",
]
