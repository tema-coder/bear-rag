"""DTO use case-ов application-слоя (без I/O и без тяжёлых зависимостей).

Значения — только примитивы: результат индексации сериализуется в HTTP-ответ
(A.8) и печатается в CLI, поэтому DTO не держит ссылок на ``Chunk``,
провайдеров или объекты хранилища. Импорт модуля не тянет ``torch``,
``transformers``, ``numpy`` и ``qdrant_client`` (TECH-9, REQ-24).
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["IndexResult"]


@dataclass(frozen=True)
class IndexResult:
    """Итог индексации одного документа одной версии.

    Attributes:
        document_id: id документа в том виде, в каком пришёл в use case.
        session_id: сессия индексации (payload ``session_id``, A.3).
        collection: имя коллекции векторного хранилища.
        indexed: сколько точек записано (``upsert``).
        deleted: сколько точек удалено перед вставкой (идемпотентность,
            REQ-8/AC-2). Первая индексация даёт ``0``.
        embedded_batches: число вызовов ``embed_batch`` (REQ-20).
        sparse_batches: число вызовов ``encode_batch`` (REQ-20).
        duration_ms: суммарная длительность use case, миллисекунды.
    """

    document_id: str
    session_id: str
    collection: str
    indexed: int
    deleted: int
    embedded_batches: int
    sparse_batches: int
    duration_ms: float
