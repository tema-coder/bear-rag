"""UploadDocumentService: загрузка оригинала и постановка ingestion-job.

Порядок шагов — REQ-B3: validate → authorize upload → Document(UPLOADING)
→ put original → persist StoredObject → Document(UPLOADED) →
IngestionJob(QUEUED) → publish → 202 DTO.

Сервис зависит только от портов ``bear.domain.ports``. Ключ объекта
строится здесь же (без импорта ``bear.infrastructure``) и повторяет
архитектурный формат ``tenant/.../spaces/.../documents/.../versions/...``.

Компенсация: любая ошибка после создания документа удаляет объект из
хранилища и soft-delete'ит документ, поэтому он не остаётся в
``UPLOADING`` (AC S2-T1).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from uuid import UUID

from bear.domain.dto import UploadRequest, UploadResult
from bear.domain.entities import Document, IngestionJob, User
from bear.domain.enums import DocumentStatus, IngestionJobStatus
from bear.domain.errors import NotFoundError, PermissionDeniedError, ValidationError
from bear.domain.ports import (
    AuthorizationProvider,
    CacheStore,
    DocumentRepository,
    IngestionJobRepository,
    ObjectStorage,
    SpaceRepository,
    StoredObjectRepository,
    StreamsPublisher,
)

__all__ = [
    "ALLOWED_EXTENSIONS",
    "ALLOWED_MIME_TYPES",
    "UploadDocumentService",
]

#: 17 расширений из ``rag_parser`` (14 форматов; jpg/jpeg и html/htm — пары).
ALLOWED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".docx",
        ".doc",
        ".odt",
        ".rtf",
        ".xlsx",
        ".xls",
        ".csv",
        ".tsv",
        ".pdf",
        ".png",
        ".jpg",
        ".jpeg",
        ".html",
        ".htm",
        ".txt",
        ".xml",
        ".md",
    }
)

_EXTENSION_MIME_TYPES: Mapping[str, str] = {
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".doc": "application/msword",
    ".odt": "application/vnd.oasis.opendocument.text",
    ".rtf": "application/rtf",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".xls": "application/vnd.ms-excel",
    ".csv": "text/csv",
    ".tsv": "text/tab-separated-values",
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".html": "text/html",
    ".htm": "text/html",
    ".txt": "text/plain",
    ".xml": "application/xml",
    ".md": "text/markdown",
}

ALLOWED_MIME_TYPES: frozenset[str] = frozenset(
    {
        *_EXTENSION_MIME_TYPES.values(),
        "application/octet-stream",
        "application/zip",
        "application/x-ole-storage",
        "text/x-markdown",
        "text/xml",
    }
)

_MAX_OBJECT_KEY_LENGTH = 1024
_DEFAULT_MAX_UPLOAD_BYTES = 100 * 1024 * 1024
_DEFAULT_IDEMPOTENCY_TTL_S = 24 * 60 * 60


@dataclass(frozen=True, slots=True)
class _ValidatedUpload:
    filename: str
    extension: str
    mime_type: str
    size: int
    checksum: str


class UploadDocumentService:
    """Постановка загрузки в очередь ингестии (REQ-B3/B16)."""

    def __init__(
        self,
        documents: DocumentRepository,
        jobs: IngestionJobRepository,
        storage: ObjectStorage,
        spaces: SpaceRepository,
        authorization: AuthorizationProvider,
        publisher: StreamsPublisher,
        settings: Any,
        *,
        objects: StoredObjectRepository | None = None,
        cache: CacheStore | None = None,
        idempotency_ttl_s: int = _DEFAULT_IDEMPOTENCY_TTL_S,
    ) -> None:
        self._documents = documents
        self._jobs = jobs
        self._storage = storage
        self._spaces = spaces
        self._authorization = authorization
        self._publisher = publisher
        self._settings = settings
        self._objects = objects
        self._cache = cache
        self._idempotency_ttl_s = max(1, int(idempotency_ttl_s))

    async def execute(
        self,
        user: User,
        request: UploadRequest,
        data: bytes,
        *,
        idempotency_key: str | None = None,
    ) -> UploadResult:
        """Валидирует запрос, сохраняет оригинал и создаёт job.

        При повторе с тем же ``Idempotency-Key`` возвращает существующие
        ``document_id``/``job_id`` и не создаёт новый документ (REQ-B16).
        """

        payload = bytes(data)
        validated = _validate(request, payload, self._settings)

        if not await self._authorization.can_upload(user, request.space_id):
            raise PermissionDeniedError("upload is forbidden")

        repeated = await self._replay_idempotent(
            user, request.space_id, idempotency_key
        )
        if repeated is not None:
            return repeated

        space = await self._spaces.get(request.space_id)
        if space is None:
            raise NotFoundError("space not found")

        document = Document(
            tenant_id=space.tenant_id,
            space_id=space.id,
            owner_id=user.id,
            filename=validated.filename,
            mime_type=validated.mime_type,
            size=validated.size,
            checksum=validated.checksum,
            status=DocumentStatus.UPLOADING,
        )
        document = await self._documents.create(document)

        object_key = _document_object_key(
            tenant_id=space.tenant_id,
            space_id=space.id,
            document_id=document.id,
            version=document.version,
            filename=validated.filename,
        )
        object_was_created = False
        try:
            stored = await self._storage.put(
                object_key,
                payload,
                content_type=validated.mime_type,
            )
            object_was_created = True
            original = replace(
                stored,
                metadata={
                    **dict(stored.metadata),
                    "document_id": str(document.id),
                    "document_version": int(document.version),
                    "kind": "original",
                },
            )
            if self._objects is not None:
                original = await self._objects.create(original)

            uploaded = replace(
                document,
                status=DocumentStatus.UPLOADED,
                original_object_id=original.id,
                size=validated.size,
                checksum=validated.checksum,
                mime_type=validated.mime_type,
                metadata={
                    **dict(document.metadata),
                    "original_object_key": object_key,
                },
            )
            uploaded = await self._documents.update(uploaded)

            job = IngestionJob(
                document_id=document.id,
                document_version=document.version,
                status=IngestionJobStatus.QUEUED,
                priority=1,
                metadata={
                    "tenant_id": str(space.tenant_id),
                    "space_id": str(space.id),
                },
            )
            job = await self._jobs.create(job)
            await self._publisher.publish(job)
        except Exception:
            await self._compensate(document, object_key, object_was_created)
            raise

        result = UploadResult(
            document_id=uploaded.id,
            job_id=job.id,
            status=DocumentStatus.UPLOADED,
        )
        await self._remember_idempotent(user, request.space_id, idempotency_key, result)
        return result

    # ------------------------------------------------------------------
    # Идемпотентность
    # ------------------------------------------------------------------

    @staticmethod
    def _idempotency_cache_key(
        user: User,
        space_id: UUID,
        idempotency_key: str,
    ) -> str:
        digest = hashlib.sha256(idempotency_key.encode("utf-8")).hexdigest()
        return f"bear:upload:idem:{user.id}:{space_id}:{digest}"

    async def _replay_idempotent(
        self,
        user: User,
        space_id: UUID,
        idempotency_key: str | None,
    ) -> UploadResult | None:
        if idempotency_key is None or not idempotency_key.strip():
            return None
        if self._cache is None:
            return None
        cache_key = self._idempotency_cache_key(user, space_id, idempotency_key)
        raw = await self._cache.get(cache_key)
        if raw is None:
            return None
        try:
            data = json.loads(raw)
            document_id = UUID(str(data["document_id"]))
            job_id = UUID(str(data["job_id"]))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            return None
        document = await self._documents.get(document_id)
        if document is None:
            return None
        return UploadResult(
            document_id=document_id,
            job_id=job_id,
            status=document.status,
        )

    async def _remember_idempotent(
        self,
        user: User,
        space_id: UUID,
        idempotency_key: str | None,
        result: UploadResult,
    ) -> None:
        if idempotency_key is None or not idempotency_key.strip():
            return
        if self._cache is None:
            return
        cache_key = self._idempotency_cache_key(user, space_id, idempotency_key)
        value = json.dumps(
            {
                "document_id": str(result.document_id),
                "job_id": str(result.job_id),
            },
            separators=(",", ":"),
        )
        await self._cache.set(
            cache_key,
            value,
            ttl_s=self._idempotency_ttl_s,
        )

    # ------------------------------------------------------------------
    # Компенсация
    # ------------------------------------------------------------------

    async def _compensate(
        self,
        document: Document,
        object_key: str,
        object_was_created: bool,
    ) -> None:
        """Убирает частично созданный документ; ошибки уборки не маскируют причину."""

        if object_was_created:
            try:
                await self._storage.delete(object_key)
            except Exception:  # noqa: BLE001, S110 - компенсация best-effort
                pass
        try:
            await self._documents.delete(document.id)
        except Exception:  # noqa: BLE001, S110 - исходная ошибка важнее
            pass


# ----------------------------------------------------------------------
# Валидация и ключи
# ----------------------------------------------------------------------


def _validate(
    request: UploadRequest,
    data: bytes,
    settings: Any,
) -> _ValidatedUpload:
    if not isinstance(request, UploadRequest):
        raise ValidationError("upload request is invalid")

    filename = str(request.filename).strip()
    if not filename:
        raise ValidationError("filename is required")
    if Path(filename).name != filename or ".." in Path(filename).parts:
        raise ValidationError("filename must not contain a path")

    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise ValidationError("unsupported document extension")

    mime_type = request.mime_type
    if mime_type is None:
        mime_type = _EXTENSION_MIME_TYPES[extension]
    else:
        mime_type = str(mime_type).strip().lower()
        if mime_type not in ALLOWED_MIME_TYPES:
            raise ValidationError("unsupported document MIME type")

    size = len(data)
    if size == 0:
        raise ValidationError("document is empty")
    max_bytes = int(getattr(settings, "max_upload_bytes", _DEFAULT_MAX_UPLOAD_BYTES))
    if size > max_bytes:
        raise ValidationError("document exceeds the maximum upload size")
    if int(request.size) != size:
        raise ValidationError("declared document size does not match upload")

    checksum = hashlib.sha256(data).hexdigest()
    if (
        request.checksum is not None
        and str(request.checksum).strip()
        and str(request.checksum).strip().lower() != checksum
    ):
        raise ValidationError("document checksum does not match upload")

    return _ValidatedUpload(
        filename=filename,
        extension=extension,
        mime_type=mime_type,
        size=size,
        checksum=checksum,
    )


def _safe_component(value: object, name: str) -> str:
    text = str(value).strip()
    if not text or "/" in text or "\\" in text or text in {".", ".."}:
        raise ValidationError(f"{name} is not a safe object key component")
    return text


def _document_object_key(
    *,
    tenant_id: UUID,
    space_id: UUID,
    document_id: UUID,
    version: int,
    filename: str,
    kind: str = "original",
) -> str:
    if int(version) < 1:
        raise ValidationError("document version must be >= 1")
    safe_filename = Path(filename).name
    if not safe_filename or safe_filename != filename:
        raise ValidationError("filename is not a safe object key component")
    key = "/".join(
        (
            "tenant",
            _safe_component(tenant_id, "tenant_id"),
            "spaces",
            _safe_component(space_id, "space_id"),
            "documents",
            _safe_component(document_id, "document_id"),
            "versions",
            str(int(version)),
            _safe_component(kind, "kind"),
            _safe_component(safe_filename, "filename"),
        )
    )
    if len(key) > _MAX_OBJECT_KEY_LENGTH:
        raise ValidationError("object key is too long")
    return key
