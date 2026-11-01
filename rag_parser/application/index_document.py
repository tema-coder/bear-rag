"""Use case индексации документа в векторное хранилище (REQ-11, A.3).

Сервис связывает порты :mod:`rag_parser.core.ports` и ничего не знает о
конкретных реализациях: ни Qdrant, ни Qwen3/SPLADE, ни pydantic-моделях
транспорта. Поэтому он одинаково работает в тестах (stub-провайдеры +
``InMemoryVectorStore``) и в проде.

Порядок шагов зафиксирован (REQ-20, AC-3):

1. валидация аргументов — **до** любых побочных эффектов;
2. расчёт всех dense- и sparse-векторов батчами (ошибка провайдера здесь
   не должна оставить хранилище в полуразобранном состоянии);
3. ``delete`` точек этого документа в этой сессии — **всех версий**
   (идемпотентность, REQ-8/AC-2);
4. ``upsert`` новых точек.

Скоуп удаления — ``session_id`` + ``document_id``, без ``document_version``:
повторная индексация документа вытесняет предыдущую версию (REQ-8, ADR-002),
а версия остаётся атрибутом точки в payload (A.3) для фильтрации поиска.

Payload строится **новым dict на каждую точку** ровно по таблице A.3:
``chunk.metadata`` только читается, ``text`` (raw) и ``text_for_embedding``
(обогащённый) не переставляются. В логи уходят только счётчики и
идентификаторы — без текстов документов и payload (REQ-19).

``point.id`` детерминированно выводится из скоупа и чанка:
``uuid5(POINT_NAMESPACE, f"{tenant_id}:{space_id}:{session_id}:{chunk.id}")``.
Поэтому одинаковые чанки в разных сессиях/тенантах/пространствах дают разные
точки и не перезаписывают друг друга (L-02), а переиндексация в той же сессии
сохраняет id (внешние ссылки не ломаются). ``POINT_NAMESPACE`` — часть схемы
ключа: менять его нельзя без миграции индекса.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Sequence, Tuple
from uuid import UUID, uuid5

from rag_parser.application.dto import IndexResult
from rag_parser.core.config import Settings
from rag_parser.core.entities import Chunk
from rag_parser.core.errors import (
    ConfigurationError,
    NoChunksError,
    TooManyChunksError,
)
from rag_parser.core.ids import canonical_document_id
from rag_parser.core.ports import (
    EmbeddingProvider,
    RetrievalFilters,
    SparseEncoder,
    SparseVector,
    VectorPoint,
    VectorStore,
)

__all__ = ["IndexDocumentService", "POINT_NAMESPACE"]

logger = logging.getLogger(__name__)

#: Неймспейс uuid5 для id точек индекса. Часть схемы хранилища: изменение
#: значения сделает все существующие точки недостижимыми по новым id, поэтому
#: менять его можно только вместе с миграцией/переиндексацией коллекции.
POINT_NAMESPACE = UUID("6f1c8f0e-9f2a-4d3b-8c1e-5a7d0b2c4e6f")


def _point_id(
    *,
    chunk_id: UUID,
    session_id: str,
    tenant_id: str,
    space_id: str,
) -> UUID:
    """Id точки, производный от скоупа и чанка (L-02).

    Детерминированный ``uuid5`` (не ``uuid4``): одинаковый чанк в одном скоупе
    всегда получает одну и ту же точку, а в разных сессиях/тенантах/
    пространствах — разные, поэтому ``upsert`` чужой сессии не перезаписывает
    точку. ``payload["chunk_id"]`` при этом остаётся исходным ``str(chunk_id)``.
    """
    return uuid5(
        POINT_NAMESPACE,
        f"{tenant_id}:{space_id}:{session_id}:{chunk_id}",
    )



def _embedding_input(chunk: Chunk) -> str:
    """Вход эмбеддера и sparse-энкодера: ``text_for_embedding or text`` (A.5.1).

    Правило потребителя из ADR-003: ``text_for_embedding = None`` означает
    «обогащения нет», и только тогда берётся raw ``text``.
    """
    return chunk.text_for_embedding or chunk.text


def _batch_size(name: str, value: Any) -> int:
    """Приводит размер батча к положительному int (иначе ``ConfigurationError``).

    ``Settings`` валидирует значения на старте, но use case может получить
    любой объект настроек (тесты, CLI-конфиг), а ``range(..., 0)`` дал бы
    невнятный ``ValueError`` уже после обращения к провайдеру.
    """
    try:
        size = int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"{name} must be an integer; got {value!r}") from exc
    if size <= 0:
        raise ConfigurationError(f"{name} must be greater than 0; got {size}")
    return size


def _max_chunks(settings: Any) -> int:
    """Предел чанков на документ из настроек (M-02).

    ``Settings`` валидирует диапазон на старте, но use case принимает и
    произвольный объект настроек (тесты/CLI): некорректное значение — это
    ``ConfigurationError``, а не отключённая защита. Отсутствие атрибута
    трактуется как дефолт ``10_000`` (совместимость со stub-настройками).
    """
    raw = getattr(settings, "MAX_CHUNKS_PER_DOCUMENT", 10_000)
    try:
        limit = int(raw)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(
            f"MAX_CHUNKS_PER_DOCUMENT must be an integer; got {raw!r}"
        ) from exc
    if limit <= 0:
        raise ConfigurationError(
            f"MAX_CHUNKS_PER_DOCUMENT must be greater than 0; got {limit}"
        )
    return limit


def _payload(
    chunk: Chunk,
    *,
    document_id: str,
    document_version: int,
    session_id: str,
    tenant_id: str,
    space_id: str,
    filename: str,
    mime_type: str | None,
) -> Dict[str, Any]:
    """Собирает payload точки строго по таблице A.3 (REQ-22: новый dict).

    ``chunk.metadata`` только читается через ``.get`` — сервис не добавляет,
    не удаляет и не переупорядочивает ключи входного словаря. Все значения —
    неизменяемые примитивы чанка/аргументов, поэтому payload не алиасит
    ``metadata``.
    """
    metadata = chunk.metadata
    return {
        "chunk_id": str(chunk.id),
        "document_id": document_id,
        "document_version": document_version,
        "sequence": chunk.sequence,
        "session_id": session_id,
        "tenant_id": tenant_id,
        "space_id": space_id,
        "block_type": metadata.get("block_type"),
        "parent_id": metadata.get("parent_id"),
        "breadcrumb": metadata.get("breadcrumb") or None,
        "chunk_order": metadata.get("chunk_order"),
        "token_count": chunk.token_count,
        "mime_type": mime_type,
        "filename": filename,
        "text": chunk.text,
        "text_for_embedding": chunk.text_for_embedding or None,
    }


class IndexDocumentService:
    """Индексирует чанки одного документа одной версии (REQ-11).

    Зависимости — только порты и ``Settings``: смена провайдера/бэкенда не
    требует правок use case (REQ-10). ``point.id`` = ``uuid5`` от
    (tenant, space, session, chunk.id): менять namespace без миграции индекса
    нельзя.
    """

    def __init__(
        self,
        embedding: EmbeddingProvider,
        sparse: SparseEncoder,
        store: VectorStore,
        settings: Settings,
    ) -> None:
        self._embedding = embedding
        self._sparse = sparse
        self._store = store
        self._settings = settings

    # ------------------------------------------------------------------ #
    # Публичный API
    # ------------------------------------------------------------------ #
    def execute(
        self,
        document_id: str,
        chunks: Sequence[Chunk],
        session_id: str,
        filename: str,
        mime_type: str | None,
        document_version: int,
    ) -> IndexResult:
        """Индексирует ``chunks`` документа ``document_id`` версии ``document_version``.

        Args:
            document_id: id документа (сравнивается со ``chunk.document_id``).
            chunks: чанки в порядке документа; порядок точек сохраняется.
            session_id: сессия индексации; входит в скоуп удаления и payload.
            filename: имя исходного файла (payload A.3).
            mime_type: MIME-тип или ``None`` (payload A.3).
            document_version: версия документа; в payload новых точек, а
                старые версии того же документа в этой сессии вытесняются
                (REQ-8/ADR-002: ``delete`` по ``document_id``+``session_id``).

        Returns:
            :class:`IndexResult` со счётчиками и длительностью.

        Raises:
            NoChunksError: ``chunks`` пуст — индексировать нечего.
            TooManyChunksError: чанков больше ``MAX_CHUNKS_PER_DOCUMENT``;
                проверка стоит до ``delete``/``upsert``, индекс не меняется.
            ConfigurationError: неполный скоуп (``session_id``), чанк из
                другого документа/версии, пустой ``text`` или неположительный
                размер батча.
            ModelUnavailableError: провайдер не смог посчитать векторы;
                хранилище при этом не меняется (delete/upsert не вызывались).
        """
        started = time.perf_counter()
        # Снимок входа: последующие шаги работают только с собственным tuple,
        # входная последовательность не пересобирается (REQ-22).
        items: Tuple[Chunk, ...] = tuple(chunks)
        if not items:
            raise NoChunksError(
                f"document {document_id!r} has no chunks to index"
            )

        # L-01: payload, фильтры и сравнение чанков — одна каноническая форма
        # (dashed UUID), даже если вызывающий передал 32-hex.
        document_id = canonical_document_id(document_id)
        # M-02: предел проверяется до расчёта векторов и до delete/upsert —
        # при превышении индекс не меняется.
        limit = _max_chunks(self._settings)
        if len(items) > limit:
            raise TooManyChunksError(len(items), limit)

        tenant_id = self._settings.DEFAULT_TENANT_ID
        space_id = self._settings.DEFAULT_SPACE_ID
        # Скоуп удаления валидируется до побочных эффектов (RISK-6, M-01).
        # REQ-8/ADR-002: документ принадлежит сессии целиком, поэтому
        # document_version в фильтр НЕ попадает — переиндексация новой
        # версии вытесняет точки предыдущей, а не сосуществует с ними.
        delete_filters = RetrievalFilters.scoped(
            session_id,
            tenant_id,
            space_id,
            document_id=document_id,
        )
        self._validate_chunks(
            items,
            document_id=document_id,
            document_version=document_version,
        )

        texts = [_embedding_input(chunk) for chunk in items]
        dense_vectors, embedded_batches = self._embed(texts)
        sparse_vectors, sparse_batches = self._encode(texts)

        points = [
            VectorPoint(
                id=_point_id(
                    chunk_id=chunk.id,
                    session_id=session_id,
                    tenant_id=tenant_id,
                    space_id=space_id,
                ),
                dense=dense_vector,
                sparse=sparse_vector,
                payload=_payload(
                    chunk,
                    document_id=document_id,
                    document_version=document_version,
                    session_id=session_id,
                    tenant_id=tenant_id,
                    space_id=space_id,
                    filename=filename,
                    mime_type=mime_type,
                ),
            )
            for chunk, dense_vector, sparse_vector in zip(
                items, dense_vectors, sparse_vectors
            )
        ]

        # Только после успешного расчёта всех векторов: иначе ошибка
        # провайдера оставила бы документ без индекса (AC-3).
        deleted = self._store.delete(delete_filters)
        indexed = self._store.upsert(points)
        duration_ms = (time.perf_counter() - started) * 1000.0

        collection = str(self._settings.QDRANT_COLLECTION)
        logger.info(
            "index_document document_id=%s session_id=%s version=%s "
            "collection=%s indexed=%d deleted=%d duration_ms=%.1f",
            document_id,
            session_id,
            document_version,
            collection,
            indexed,
            deleted,
            duration_ms,
        )
        return IndexResult(
            document_id=document_id,
            session_id=session_id,
            collection=collection,
            indexed=indexed,
            deleted=deleted,
            embedded_batches=embedded_batches,
            sparse_batches=sparse_batches,
            duration_ms=duration_ms,
        )

    # ------------------------------------------------------------------ #
    # Внутреннее
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate_chunks(
        chunks: Sequence[Chunk],
        *,
        document_id: str,
        document_version: int,
    ) -> None:
        """Проверяет принадлежность и непустоту чанков (до побочных эффектов).

        Raises:
            ConfigurationError: чанк чужого документа/версии или пустой
                ``text``. Сообщение содержит только id чанка и идентификаторы,
                но не текст (REQ-19).
        """
        for chunk in chunks:
            if canonical_document_id(str(chunk.document_id)) != canonical_document_id(
                document_id
            ):
                raise ConfigurationError(
                    f"chunk {chunk.id} belongs to document "
                    f"{str(chunk.document_id)!r}, not {document_id!r}"
                )
            if chunk.document_version != document_version:
                raise ConfigurationError(
                    f"chunk {chunk.id} has document_version "
                    f"{chunk.document_version!r}, not {document_version!r}"
                )
            if not isinstance(chunk.text, str) or not chunk.text.strip():
                raise ConfigurationError(
                    f"chunk {chunk.id} has empty text and cannot be indexed"
                )

    def _embed(self, texts: Sequence[str]) -> Tuple[List[Tuple[float, ...]], int]:
        """Считает dense-векторы батчами ``EMBEDDING_BATCH_SIZE`` (REQ-20).

        Возвращает кортеж-векторы (копия значений провайдера) и число
        вызовов ``embed_batch``. Ошибки провайдера пробрасываются как есть.
        """
        size = _batch_size("EMBEDDING_BATCH_SIZE", self._settings.EMBEDDING_BATCH_SIZE)
        vectors: List[Tuple[float, ...]] = []
        calls = 0
        for start in range(0, len(texts), size):
            batch = texts[start : start + size]
            vectors.extend(
                tuple(float(value) for value in vector)
                for vector in self._embedding.embed_batch(batch)
            )
            calls += 1
        self._require_aligned("embed_batch", len(vectors), len(texts))
        return vectors, calls

    def _encode(self, texts: Sequence[str]) -> Tuple[List[SparseVector], int]:
        """Считает sparse-векторы батчами ``SPARSE_BATCH_SIZE`` (REQ-20)."""
        size = _batch_size("SPARSE_BATCH_SIZE", self._settings.SPARSE_BATCH_SIZE)
        vectors: List[SparseVector] = []
        calls = 0
        for start in range(0, len(texts), size):
            batch = texts[start : start + size]
            vectors.extend(
                SparseVector(
                    indices=tuple(int(index) for index in vector.indices),
                    values=tuple(float(value) for value in vector.values),
                )
                for vector in self._sparse.encode_batch(batch)
            )
            calls += 1
        self._require_aligned("encode_batch", len(vectors), len(texts))
        return vectors, calls

    @staticmethod
    def _require_aligned(name: str, produced: int, expected: int) -> None:
        """Провайдер обязан вернуть ровно один вектор на текст.

        Raises:
            ConfigurationError: число векторов не совпало с числом текстов;
                иначе точки получили бы чужие векторы.
        """
        if produced != expected:
            raise ConfigurationError(
                f"{name} returned {produced} vectors for {expected} texts"
            )
