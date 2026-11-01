"""DTO use case-ов application-слоя (без I/O и без тяжёлых зависимостей).

Значения — только примитивы: результат индексации сериализуется в HTTP-ответ
(A.8) и печатается в CLI, поэтому DTO не держит ссылок на ``Chunk``,
провайдеров или объекты хранилища. Импорт модуля не тянет ``torch``,
``transformers``, ``numpy`` и ``qdrant_client`` (TECH-9, REQ-24).
"""

from __future__ import annotations

from dataclasses import dataclass

from rag_parser.core.ports import SearchHit

__all__ = ["IndexResult", "SearchResult", "SearchTimings"]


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


@dataclass(frozen=True)
class SearchTimings:
    """Покомпонентные тайминги поиска (REQ-12), миллисекунды.

    Attributes:
        embedding_ms: ``embed_query`` (dense-вектор запроса).
        sparse_ms: ``encode_query`` (sparse-вектор запроса).
        search_ms: ``search_hybrid`` (обе ветки + RRF).
        rerank_ms: реранк; ``0.0``, если реранк не выполнялся
            (``use_rerank=False``, пустая выдача или нет реранкера).
        total_ms: полное время use case от валидации до результата;
            всегда ``>= max`` остальных полей.
    """

    embedding_ms: float
    sparse_ms: float
    search_ms: float
    rerank_ms: float
    total_ms: float


@dataclass(frozen=True)
class SearchResult:
    """Итог поиска: хиты и фактические (после clamp) лимиты (REQ-12).

    ``hits`` — неизменяемый кортеж, отсортированный по ``score`` по убыванию
    (тай-брейк — ``chunk_id`` по возрастанию), длиной не больше ``top_k``.
    ``top_k``/``prefetch``/``rerank_candidates`` — значения, реально
    применённые к хранилищу и реранкеру (R-4: clamp входа, а не эхо
    аргументов вызывающего).
    """

    query: str
    hits: tuple[SearchHit, ...]
    timings: SearchTimings
    top_k: int
    prefetch: int
    rerank_candidates: int
    use_rerank: bool
