"""Порты BEAR (гексагональная архитектура).

Все операции ввода-вывода — ``async def`` (TECH-1/ADR-017). Порты зависят
только от домена и стандартной библиотеки; адаптеры (PostgreSQL, Qdrant,
MinIO, Redis, Infinity) реализуют их в ``bear.infrastructure``.

Сигнатуры соответствуют Приложению B.4 ТЗ. ``info()`` у моделей — не I/O и
остаётся синхронным.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any, Protocol, runtime_checkable
from uuid import UUID

from bear.domain.dto import BranchHit, IndexStats, RetrievalScope
from bear.domain.entities import (
    Chunk,
    CollectionSpec,
    Document,
    IngestionJob,
    ModelDescriptor,
    ParsedDocument,
    Space,
    SpaceMembership,
    SpaceRetrievalConfig,
    SparseVector,
    StoredObject,
    Tenant,
    User,
    VectorPoint,
)

__all__ = [
    "AttachmentExtractor",
    "AuthenticationProvider",
    "AuthorizationProvider",
    "CacheStore",
    "ChunkRepository",
    "ChunkingStrategy",
    "DocumentParser",
    "DocumentRepository",
    "EmbeddingProvider",
    "IngestionJobRepository",
    "ObjectStorage",
    "Reranker",
    "SpaceMembershipRepository",
    "SpaceRepository",
    "SpaceRetrievalConfigRepository",
    "SparseEncoder",
    "StoredObjectRepository",
    "StreamsPublisher",
    "TenantRepository",
    "UserRepository",
    "VectorIndex",
]


@runtime_checkable
class TenantRepository(Protocol):
    """Хранилище тенантов."""

    async def create(self, tenant: Tenant) -> Tenant: ...

    async def get(self, tenant_id: UUID) -> Tenant | None: ...


@runtime_checkable
class UserRepository(Protocol):
    """Хранилище пользователей."""

    async def create(self, user: User) -> User: ...

    async def get(self, user_id: UUID) -> User | None: ...

    async def find_by_external_subject(self, external_subject: str) -> User | None: ...


@runtime_checkable
class SpaceRepository(Protocol):
    """Хранилище пространств."""

    async def get(self, space_id: UUID) -> Space | None: ...

    async def list_for_user(self, user_id: UUID) -> list[Space]: ...


@runtime_checkable
class SpaceMembershipRepository(Protocol):
    """Хранилище членства в space."""

    async def get(self, space_id: UUID, user_id: UUID) -> SpaceMembership | None: ...

    async def list_for_space(self, space_id: UUID) -> list[SpaceMembership]: ...

    async def upsert(self, membership: SpaceMembership) -> SpaceMembership: ...


@runtime_checkable
class DocumentRepository(Protocol):
    """Репозиторий документов (system of record)."""

    async def create(self, document: Document) -> Document: ...

    async def get(self, document_id: UUID) -> Document | None: ...

    async def update(self, document: Document) -> Document: ...

    async def delete(self, document_id: UUID) -> bool: ...

    async def list_by_space(
        self,
        tenant_id: UUID,
        space_id: UUID,
        *,
        limit: int,
        offset: int,
    ) -> list[Document]: ...

    async def find_by_checksum(self, space_id: UUID, checksum: str) -> Document | None: ...


@runtime_checkable
class StoredObjectRepository(Protocol):
    """Репозиторий объектов S3/MinIO."""

    async def create(self, stored_object: StoredObject) -> StoredObject: ...

    async def get(self, object_id: UUID) -> StoredObject | None: ...

    async def list_by_document(
        self,
        document_id: UUID,
        document_version: int | None = None,
    ) -> list[StoredObject]: ...

    async def delete(self, object_id: UUID) -> bool: ...


@runtime_checkable
class IngestionJobRepository(Protocol):
    """Репозиторий задач ингестии."""

    async def create(self, job: IngestionJob) -> IngestionJob: ...

    async def get(self, job_id: UUID) -> IngestionJob | None: ...

    async def update(self, job: IngestionJob) -> IngestionJob: ...

    async def claim_next(self, worker_id: str) -> IngestionJob | None: ...


@runtime_checkable
class ChunkRepository(Protocol):
    """Репозиторий чанков и parent expansion."""

    async def create_many(self, chunks: Sequence[Chunk]) -> int: ...

    async def list_by_document_version(
        self,
        document_id: UUID,
        version: int,
    ) -> list[Chunk]: ...

    async def list_by_parent(
        self,
        document_id: UUID,
        version: int,
        parent_id: str,
    ) -> list[Chunk]: ...

    async def delete_by_document(
        self,
        document_id: UUID,
        *,
        version: int | None = None,
    ) -> int: ...


@runtime_checkable
class SpaceRetrievalConfigRepository(Protocol):
    """Репозиторий retrieval-конфигурации space."""

    async def get(self, space_id: UUID) -> SpaceRetrievalConfig | None: ...

    async def upsert(self, config: SpaceRetrievalConfig) -> SpaceRetrievalConfig: ...


@runtime_checkable
class VectorIndex(Protocol):
    """Векторный индекс: коллекции, upsert, две ветки поиска, parent scroll."""

    async def ensure_collection(self, spec: CollectionSpec) -> None: ...

    async def upsert(self, points: Sequence[VectorPoint]) -> int: ...

    async def delete_by_document(
        self,
        scope: RetrievalScope,
        document_id: UUID,
        version: int | None,
    ) -> int: ...

    async def search_dense(
        self,
        vector: Sequence[float],
        scope: RetrievalScope,
        top_k: int,
    ) -> list[BranchHit]: ...

    async def search_sparse(
        self,
        vector: SparseVector,
        scope: RetrievalScope,
        top_k: int,
    ) -> list[BranchHit]: ...

    async def scroll_by_parent(
        self,
        scope: RetrievalScope,
        document_id: UUID,
        version: int,
        parent_id: str,
    ) -> list[Chunk]: ...

    async def stats(self, scope: RetrievalScope) -> IndexStats: ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Dense-эмбеддинги (Infinity или локальная HF-модель)."""

    async def embed(self, text: str) -> list[float]: ...

    async def embed_batch(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...

    def info(self) -> ModelDescriptor: ...


@runtime_checkable
class SparseEncoder(Protocol):
    """Sparse-кодировщик (OpenSearch/MILCO/lexical/stub)."""

    async def encode(self, text: str) -> SparseVector: ...

    async def encode_batch(self, texts: Sequence[str]) -> list[SparseVector]: ...

    async def encode_query(self, text: str) -> SparseVector: ...

    def info(self) -> ModelDescriptor: ...


@runtime_checkable
class Reranker(Protocol):
    """Реранкер пассажей."""

    async def rerank(self, query: str, passages: Sequence[str]) -> list[float]: ...

    def info(self) -> ModelDescriptor: ...


@runtime_checkable
class ObjectStorage(Protocol):
    """Объектное хранилище оригиналов и attachments."""

    async def put(self, key: str, data: bytes, *, content_type: str) -> StoredObject: ...

    async def get(self, key: str) -> bytes: ...

    async def open_stream(self, key: str) -> AsyncIterator[bytes]: ...

    async def delete(self, key: str) -> bool: ...

    async def presigned_url(self, key: str, *, expires_s: int = 900) -> str: ...


@runtime_checkable
class StreamsPublisher(Protocol):
    """Публикация задач ингестии в Redis Streams."""

    async def publish(self, job: IngestionJob) -> str: ...


@runtime_checkable
class CacheStore(Protocol):
    """Простой key-value cache с TTL."""

    async def get(self, key: str) -> str | None: ...

    async def set(self, key: str, value: str, *, ttl_s: int) -> None: ...

    async def delete(self, key: str) -> bool: ...


@runtime_checkable
class AuthorizationProvider(Protocol):
    """Проверки ACL (матрица ролей, REQ-B12)."""

    async def can_access_space(self, user: User, space_id: UUID) -> bool: ...

    async def can_upload(self, user: User, space_id: UUID) -> bool: ...

    async def can_search(self, user: User, space_id: UUID) -> bool: ...

    async def can_read_document(self, user: User, document_id: UUID) -> bool: ...

    async def can_delete_document(self, user: User, document_id: UUID) -> bool: ...

    async def can_admin_space(self, user: User, space_id: UUID) -> bool: ...

    async def can_admin_system(self, user: User) -> bool: ...


@runtime_checkable
class AuthenticationProvider(Protocol):
    """Аутентификация запроса (dev ``X-User-Id`` / OIDC)."""

    async def authenticate(self, token: str) -> User | None: ...


@runtime_checkable
class DocumentParser(Protocol):
    """Парсинг оригинала в ``ParsedDocument``."""

    async def parse(self, document: Document, data: bytes) -> ParsedDocument: ...


@runtime_checkable
class ChunkingStrategy(Protocol):
    """Стратегия чанкинга распарсенного документа."""

    async def chunk(
        self,
        parsed: ParsedDocument,
        config: Mapping[str, Any],
    ) -> list[Chunk]: ...


@runtime_checkable
class AttachmentExtractor(Protocol):
    """Извлечение изображений/вложений (``NoopAttachmentExtractor`` → [])."""

    async def extract(self, parsed: ParsedDocument) -> list[StoredObject]: ...
