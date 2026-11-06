"""Application-слой BEAR: use cases поверх доменных портов.

Модули слоя не импортируют ``bear.infrastructure`` и внешние клиенты:
все зависимости приходят как порты ``bear.domain.ports``. Это позволяет
тестировать сценарии на fake-портах без PostgreSQL, MinIO, Qdrant и весов.
"""

from __future__ import annotations

from bear.application.delete_document import DeleteDocumentService, DeleteResult
from bear.application.get_document import GetDocumentService
from bear.application.get_original import GetOriginalDocumentService, OriginalDocument
from bear.application.process_document import (
    NoopAttachmentExtractor,
    ProcessDocumentUseCase,
)
from bear.application.search import SearchService
from bear.application.upload_document import UploadDocumentService

__all__ = [
    "DeleteDocumentService",
    "DeleteResult",
    "GetDocumentService",
    "GetOriginalDocumentService",
    "NoopAttachmentExtractor",
    "OriginalDocument",
    "ProcessDocumentUseCase",
    "SearchService",
    "UploadDocumentService",
]
