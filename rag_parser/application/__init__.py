"""Application-слой: use case-ы векторного контура.

Публичные имена:

* :class:`IndexDocumentService` — индексация документа (REQ-8, REQ-11, A.3);
* :class:`IndexResult` — неизменяемый итог индексации;
* :class:`SearchService` — гибридный поиск с RRF и реранком (REQ-12);
* :class:`SearchResult`, :class:`SearchTimings` — итог поиска и тайминги.

Импорт пакета не тянет ``torch``/``transformers``/``numpy``/``qdrant_client``
(TECH-9, AC-6): здесь только ``rag_parser.core`` (порты, сущности, ошибки,
настройки) и stdlib.
"""

from __future__ import annotations

from rag_parser.application.dto import IndexResult, SearchResult, SearchTimings
from rag_parser.application.index_document import IndexDocumentService
from rag_parser.application.search import SearchService

__all__ = [
    "IndexDocumentService",
    "IndexResult",
    "SearchResult",
    "SearchService",
    "SearchTimings",
]
