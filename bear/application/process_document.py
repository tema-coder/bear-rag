"""ProcessDocumentUseCase: state machine ингестии документа (REQ-B4).

Порядок:
load job/document/config → PROCESSING → load original → parse →
attachments → chunking → расчёт dense/sparse → удаление старых версий →
persist chunks → upsert points → READY/COMPLETED.

Ключевой инвариант (AC S2-T1): удаление старых векторов и upsert не
вызываются, пока не посчитаны все эмбеддинги и sparse-векторы. Ошибка
парсера/эмбеддера переводит job и документ в FAILED с безопасным текстом
(без секретов, URL хранилищ и текста документа).

Повторный job после COMPLETED идемпотентен: индекс и PostgreSQL не
меняются, возвращается текущий результат. Повтор после FAILED допустим
и пересоздаёт чанки/точки (delete → create/upsert).
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bear.domain.dto import ProcessRequest, ProcessResult, RetrievalScope
from bear.domain.entities import (
    Chunk,
    Document,
    IngestionJob,
    ParsedDocument,
    SpaceRetrievalConfig,
    SparseVector,
    StoredObject,
    VectorPoint,
)
from bear.domain.enums import DocumentStatus, IngestionJobStatus
from bear.domain.errors import (
    BearError,
    ConfigurationError,
    ModelUnavailableError,
    NotFoundError,
    ObjectStorageUnavailableError,
    ValidationError,
    VectorStoreUnavailableError,
)
from bear.domain.ports import (
    AttachmentExtractor,
    ChunkRepository,
    DocumentParser,
    DocumentRepository,
    EmbeddingProvider,
    IngestionJobRepository,
    ObjectStorage,
    SpaceRetrievalConfigRepository,
    SparseEncoder,
    StoredObjectRepository,
    VectorIndex,
)
from bear.domain.schema import SCHEMA_VERSION, build_payload

__all__ = ["NoopAttachmentExtractor", "ProcessDocumentUseCase"]


class NoopAttachmentExtractor:
    """Extractor по умолчанию: текущий ``rag_parser`` не извлекает изображения."""

    async def extract(self, parsed: ParsedDocument) -> list[StoredObject]:
        return []


@dataclass(frozen=True, slots=True)
class _ResolvedConfig:
    chunking_config: Mapping[str, Any]
    dense_model_id: str
    sparse_model_id: str
    config_hash: str


class ProcessDocumentUseCase:
    """Обрабатывает один ingestion-job от QUEUED до COMPLETED/FAILED."""

    def __init__(
        self,
        documents: DocumentRepository,
        chunks: ChunkRepository,
        jobs: IngestionJobRepository,
        storage: ObjectStorage,
        parsers: Any,
        chunking_factory: Any,
        attachments: AttachmentExtractor | None,
        embedding: EmbeddingProvider,
        sparse: SparseEncoder,
        index: VectorIndex,
        resolver: Any,
        settings: Any,
        *,
        configs: SpaceRetrievalConfigRepository | None = None,
        config: SpaceRetrievalConfig | Mapping[str, Any] | None = None,
        objects: StoredObjectRepository | None = None,
    ) -> None:
        self._documents = documents
        self._chunks = chunks
        self._jobs = jobs
        self._storage = storage
        self._parsers = parsers
        self._chunking_factory = chunking_factory
        self._attachments = attachments or NoopAttachmentExtractor()
        self._embedding = embedding
        self._sparse = sparse
        self._index = index
        self._resolver = resolver
        self._settings = settings
        self._configs = configs
        self._config = config
        self._objects = objects

    async def execute(
        self,
        request: ProcessRequest,
        *,
        worker_id: str | None = None,
    ) -> ProcessResult:
        started = time.monotonic()
        if not isinstance(request, ProcessRequest):
            raise ValidationError("process request is invalid")
        if request.job_id is None:
            raise ValidationError("job_id is required to process a document")

        job = await self._jobs.get(request.job_id)
        if job is None:
            raise NotFoundError("ingestion job not found")
        if job.document_id != request.document_id:
            raise ValidationError("job does not belong to the requested document")

        document = await self._documents.get(job.document_id)
        if document is None:
            await self._fail_job_only(
                job,
                _safe_error(NotFoundError("document not found")),
            )
            raise NotFoundError("document not found")

        if job.status is IngestionJobStatus.COMPLETED:
            return await self._completed_result(job, document)

        version = int(job.document_version)
        now = _utcnow()
        processing_job = replace(
            job,
            status=IngestionJobStatus.PROCESSING,
            started_at=job.started_at or now,
            finished_at=None,
            error=None,
            attempts=int(job.attempts) + 1,
            worker_id=worker_id or job.worker_id,
        )
        processing_document = replace(document, status=DocumentStatus.PROCESSING)

        try:
            processing_job = await self._jobs.update(processing_job)
            processing_document = await self._documents.update(processing_document)

            resolved = await self._resolve_config(document)
            data = await self._storage.get(await self._original_key(document))
            parser = self._select_parser(document)
            parsed = await parser.parse(document, data)
            await self._extract_attachments(parsed, document, version)

            chunking_config = {
                **dict(resolved.chunking_config),
                "document_version": version,
            }
            strategy = self._chunking_strategy(chunking_config)
            raw_chunks = await strategy.chunk(parsed, chunking_config)
            bound = _bind_chunks(raw_chunks, document, version)
            _validate_chunk_count(bound, self._settings)

            texts = tuple(chunk.text_for_embedding or chunk.text for chunk in bound)
            dense_vectors = await self._dense_vectors(texts)
            sparse_vectors = await self._sparse_vectors(texts)
            points = _build_points(
                bound,
                dense_vectors,
                sparse_vectors,
                document=document,
                config=resolved,
                created_at=now,
            )

            # Только после успешного расчёта dense+sparse.
            scope = _scope(document, version)
            await self._index.delete_by_document(scope, document.id, None)
            await self._chunks.delete_by_document(document.id)
            await self._chunks.create_many(bound)
            points_count = await self._index.upsert(points)

            ready = replace(processing_document, status=DocumentStatus.READY)
            ready = await self._documents.update(ready)
            completed = replace(
                processing_job,
                status=IngestionJobStatus.COMPLETED,
                finished_at=_utcnow(),
                error=None,
            )
            await self._jobs.update(completed)
        except Exception as exc:
            await self._mark_failed(processing_document, processing_job, exc)
            raise

        return ProcessResult(
            document_id=document.id,
            document_version=version,
            chunks_count=len(bound),
            points_count=int(points_count),
            status=DocumentStatus.READY,
            duration_ms=(time.monotonic() - started) * 1000.0,
        )

    # ------------------------------------------------------------------
    # Идемпотентность и ошибки
    # ------------------------------------------------------------------

    async def _completed_result(
        self,
        job: IngestionJob,
        document: Document,
    ) -> ProcessResult:
        chunks = await self._chunks.list_by_document_version(
            job.document_id, int(job.document_version)
        )
        return ProcessResult(
            document_id=job.document_id,
            document_version=int(job.document_version),
            chunks_count=len(chunks),
            points_count=len(chunks),
            status=document.status,
            duration_ms=0.0,
        )

    async def _mark_failed(
        self,
        document: Document,
        job: IngestionJob,
        exc: BaseException,
    ) -> None:
        message = _safe_error(exc)
        failed_job = replace(
            job,
            status=IngestionJobStatus.FAILED,
            finished_at=_utcnow(),
            error=message,
        )
        failed_document = replace(document, status=DocumentStatus.FAILED)
        try:
            await self._documents.update(failed_document)
        except Exception:  # noqa: BLE001, S110 - сохраняем исходную ошибку
            pass
        try:
            await self._jobs.update(failed_job)
        except Exception:  # noqa: BLE001, S110 - сохраняем исходную ошибку
            pass

    async def _fail_job_only(self, job: IngestionJob, message: str) -> None:
        try:
            await self._jobs.update(
                replace(
                    job,
                    status=IngestionJobStatus.FAILED,
                    finished_at=_utcnow(),
                    error=message,
                )
            )
        except Exception:  # noqa: BLE001, S110 - исходная ошибка важнее
            pass

    # ------------------------------------------------------------------
    # Зависимости и конфиг
    # ------------------------------------------------------------------

    async def _resolve_config(self, document: Document) -> _ResolvedConfig:
        candidate: SpaceRetrievalConfig | Mapping[str, Any] | None = self._config
        if candidate is None and self._configs is not None:
            candidate = await self._configs.get(document.space_id)
        if candidate is not None:
            if isinstance(candidate, SpaceRetrievalConfig):
                return _ResolvedConfig(
                    chunking_config=dict(candidate.chunking_config),
                    dense_model_id=str(candidate.dense_model_id),
                    sparse_model_id=str(candidate.sparse_model_id),
                    config_hash=str(candidate.config_hash),
                )
            chunking = candidate.get("chunking_config", {})
            return _ResolvedConfig(
                chunking_config=dict(chunking or {}),
                dense_model_id=str(candidate.get("dense_model_id", "")),
                sparse_model_id=str(candidate.get("sparse_model_id", "")),
                config_hash=str(candidate.get("config_hash", "")),
            )

        factory = getattr(self._settings, "chunking_config", None)
        chunking_config = dict(factory()) if callable(factory) else {}
        dense_model_id = str(getattr(self._settings, "dense_model_id", "") or "")
        sparse_model_id = str(getattr(self._settings, "sparse_model_id", "") or "")
        return _ResolvedConfig(
            chunking_config=chunking_config,
            dense_model_id=dense_model_id,
            sparse_model_id=sparse_model_id,
            config_hash=str(getattr(self._settings, "config_hash", "") or ""),
        )

    def _select_parser(self, document: Document) -> DocumentParser:
        parsers = self._parsers
        if callable(getattr(parsers, "parse", None)):
            return parsers
        if isinstance(parsers, Mapping):
            suffix = Path(document.filename).suffix.lower()
            parser = parsers.get(suffix) or parsers.get("*") or parsers.get("")
            if parser is not None:
                return parser
        for name in ("get_parser", "parser_for"):
            method = getattr(parsers, name, None)
            if callable(method):
                parser = method(document.filename)
                if parser is not None:
                    return parser
        raise ConfigurationError("no parser is registered for this document")

    def _chunking_strategy(self, config: Mapping[str, Any]):
        from_config = getattr(self._chunking_factory, "from_config", None)
        if callable(from_config):
            return from_config(config)
        create = getattr(self._chunking_factory, "create", None)
        if callable(create):
            return create(config)
        chunk = getattr(self._chunking_factory, "chunk", None)
        if callable(chunk):
            return self._chunking_factory
        raise ConfigurationError("chunking factory does not provide a strategy")

    async def _extract_attachments(
        self,
        parsed: ParsedDocument,
        document: Document,
        version: int,
    ) -> None:
        extracted = tuple(await self._attachments.extract(parsed))
        if self._objects is None or not extracted:
            return
        for item in extracted:
            normalized = replace(
                item,
                metadata={
                    **dict(item.metadata),
                    "document_id": str(document.id),
                    "document_version": int(version),
                    "kind": str(item.metadata.get("kind", "attachment")),
                },
            )
            await self._objects.create(normalized)

    async def _original_key(self, document: Document) -> str:
        if self._objects is not None and document.original_object_id is not None:
            original = await self._objects.get(document.original_object_id)
            if original is not None:
                return original.object_key
        key = document.metadata.get("original_object_key")
        if isinstance(key, str) and key.strip():
            return key
        if self._objects is not None:
            for item in await self._objects.list_by_document(
                document.id, document.version
            ):
                if item.metadata.get("kind", "original") == "original":
                    return item.object_key
        raise NotFoundError("original document object not found")

    async def _dense_vectors(
        self,
        texts: Sequence[str],
    ) -> tuple[tuple[float, ...], ...]:
        if not texts:
            return ()
        vectors = tuple(await self._embedding.embed_batch(list(texts)))
        if len(vectors) != len(texts):
            raise ValidationError(
                "embedding provider returned a different number of vectors"
            )
        return tuple(tuple(float(value) for value in vector) for vector in vectors)

    async def _sparse_vectors(
        self,
        texts: Sequence[str],
    ) -> tuple[SparseVector, ...]:
        if not texts:
            return ()
        vectors = tuple(await self._sparse.encode_batch(list(texts)))
        if len(vectors) != len(texts):
            raise ValidationError(
                "sparse encoder returned a different number of vectors"
            )
        return tuple(
            vector
            if isinstance(vector, SparseVector)
            else SparseVector(indices=tuple(vector.indices), values=tuple(vector.values))
            for vector in vectors
        )


# ----------------------------------------------------------------------
# Чистые помощники
# ----------------------------------------------------------------------


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _scope(document: Document, version: int) -> RetrievalScope:
    return RetrievalScope(
        tenant_id=str(document.tenant_id),
        space_id=str(document.space_id),
        document_id=document.id,
        document_version=int(version),
    )


def _bind_chunks(
    chunks: Sequence[Chunk],
    document: Document,
    version: int,
) -> tuple[Chunk, ...]:
    bound: list[Chunk] = []
    seen: set[int] = set()
    for chunk in chunks:
        sequence = int(chunk.sequence)
        if sequence < 0:
            raise ValidationError("chunk sequence must be non-negative")
        if sequence in seen:
            raise ValidationError("chunking strategy returned duplicate sequences")
        seen.add(sequence)
        bound.append(
            replace(
                chunk,
                document_id=document.id,
                document_version=int(version),
            )
        )
    bound.sort(key=lambda item: item.sequence)
    return tuple(bound)


def _validate_chunk_count(chunks: Sequence[Chunk], settings: Any) -> None:
    limit = int(getattr(settings, "max_chunks_per_document", 10_000))
    if len(chunks) > limit:
        raise ValidationError("document produces too many chunks")


def _build_points(
    chunks: Sequence[Chunk],
    dense_vectors: Sequence[Sequence[float]],
    sparse_vectors: Sequence[SparseVector],
    *,
    document: Document,
    config: _ResolvedConfig,
    created_at: datetime,
) -> tuple[VectorPoint, ...]:
    if not (len(chunks) == len(dense_vectors) == len(sparse_vectors)):
        raise ValidationError("vectors do not match the number of chunks")
    points: list[VectorPoint] = []
    for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors, strict=True):
        payload = build_payload(
            chunk,
            tenant_id=document.tenant_id,
            space_id=document.space_id,
            filename=document.filename,
            config_hash=config.config_hash,
            dense_model_id=config.dense_model_id,
            sparse_model_id=config.sparse_model_id,
            mime_type=document.mime_type,
            created_at=created_at,
            schema_version=SCHEMA_VERSION,
        )
        points.append(
            VectorPoint(
                id=chunk.id,
                dense=tuple(dense),
                sparse=sparse,
                payload=payload,
            )
        )
    return tuple(points)


def _safe_error(exc: BaseException) -> str:
    """Фиксированный текст ошибки без секретов/URL/текста документа."""

    if isinstance(exc, ObjectStorageUnavailableError):
        return "original document is unavailable"
    if isinstance(exc, ModelUnavailableError):
        return "embedding model is unavailable"
    if isinstance(exc, VectorStoreUnavailableError):
        return "vector index is unavailable"
    if isinstance(exc, NotFoundError):
        return "required document data is missing"
    if isinstance(exc, ValidationError):
        return "document is invalid or unsupported"
    if isinstance(exc, ConfigurationError):
        return "document processing configuration error"
    if isinstance(exc, BearError):
        return f"document processing failed ({exc.code})"
    return "document processing failed"
