"""Application-слой: use case-ы векторного контура.

Публичные имена:

* :class:`IndexDocumentService` — индексация документа (REQ-8, REQ-11, A.3);
* :class:`IndexResult` — неизменяемый итог индексации.

Импорт пакета не тянет ``torch``/``transformers``/``numpy``/``qdrant_client``
(TECH-9, AC-6): здесь только ``rag_parser.core`` (порты, сущности, ошибки,
настройки) и stdlib.
"""

from __future__ import annotations

from rag_parser.application.dto import IndexResult
from rag_parser.application.index_document import IndexDocumentService

__all__ = ["IndexDocumentService", "IndexResult"]
