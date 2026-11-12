"""Composition root BEAR (REQ-B15).

Собирает граф адаптеров по ``BEAR_PROFILE``:

* ``stand`` — только память (PG/MinIO/Redis/Qdrant не создаются);
* ``dev`` — те же заглушки + dev-аутентификация, пригодно для приёмки;
* ``prod`` — PostgreSQL, MinIO, Redis, Qdrant и Infinity/локальные модели.

Неизвестный профиль/режим и неполный prod-конфиг дают
``ConfigurationError`` до первого сетевого вызова. ``ensure_collection``
вызывается ровно один раз в конце сборки.
"""

from __future__ import annotations

import hashlib
import os
import socket
from dataclasses import dataclass, field
from typing import Any, cast

from bear.application.process_document import ProcessDocumentUseCase
from bear.domain.entities import CollectionSpec, ModelDescriptor
from bear.domain.errors import ConfigurationError
from bear.domain.ports import (
    AuthenticationProvider,
    AuthorizationProvider,
    CacheStore,
    DocumentParser,
    EmbeddingProvider,
    ObjectStorage,
    Reranker,
    SparseEncoder,
    StreamsPublisher,
    VectorIndex,
)
from bear.domain.retrieval import config_hash
from bear.infrastructure.auth.authorization import (
    AllowAllAuthorization,
    AuthorizationService,
)
from bear.infrastructure.auth.dev import DevAuthenticationProvider
from bear.infrastructure.auth.oidc import OidcAuthenticationProvider
from bear.infrastructure.cache.memory import InMemoryCacheStore
from bear.infrastructure.cache.redis import RedisCacheStore
from bear.infrastructure.chunking.rag_parser_strategy import ChunkingStrategyFactory
from bear.infrastructure.config import BearSettings
from bear.infrastructure.embeddings.infinity import (
    InfinityEmbeddingProvider,
    InfinityReranker,
    InfinitySparseEncoder,
)
from bear.infrastructure.embeddings.local import (
    LocalEmbeddingProvider,
    LocalReranker,
    LocalSparseEncoder,
)
from bear.infrastructure.messaging.memory import InMemoryStreamsPublisher
from bear.infrastructure.messaging.redis_streams import (
    RedisJobStream,
    RedisStreamsPublisher,
)
from bear.infrastructure.models.config import ModelRuntimeSettings
from bear.infrastructure.models.manifest import ModelEntry, ModelManifest, load_manifest
from bear.infrastructure.models.resolver import ModelResolver
from bear.infrastructure.parsing.rag_parser_adapter import RagParserDocumentParser
from bear.infrastructure.persistence.memory.repositories import (
    build_memory_repositories,
)
from bear.infrastructure.storage.memory import InMemoryObjectStorage
from bear.infrastructure.storage.minio import MinioObjectStorage
from bear.infrastructure.vector.memory import InMemoryVectorIndex
from bear.worker.worker import IngestionWorker

__all__ = [
    "Services",
    "build_ingestion_worker",
    "build_process_document_use_case",
    "build_services",
    "collection_name",
]


@dataclass
class Services:
    """Готовый граф адаптеров для application-слоя."""

    settings: BearSettings
    repositories: Any
    storage: ObjectStorage
    publisher: StreamsPublisher
    cache: CacheStore
    vector: VectorIndex
    embedding: EmbeddingProvider
    sparse: SparseEncoder
    reranker: Reranker | None
    authentication: AuthenticationProvider
    authorization: AuthorizationProvider
    parser: DocumentParser
    chunking_factory: ChunkingStrategyFactory
    resolver: ModelResolver
    collection_spec: CollectionSpec
    collection_name: str
    config_hash: str
    dense_descriptor: ModelDescriptor
    sparse_descriptor: ModelDescriptor
    session_factory: Any = None
    session: Any = None
    engine: Any = None
    ingestion_stream: Any = None
    _resources: list[Any] = field(default_factory=list, repr=False)

    @property
    def vector_index(self) -> VectorIndex:
        """Совместимый алиас ``vector`` для последующих итераций."""

        return self.vector

    @property
    def object_storage(self) -> ObjectStorage:
        return self.storage

    @property
    def streams(self) -> StreamsPublisher:
        return self.publisher

    @property
    def authentication_provider(self) -> AuthenticationProvider:
        return self.authentication

    @property
    def authorization_provider(self) -> AuthorizationProvider:
        return self.authorization

    async def aclose(self) -> None:
        """Закрывает созданные клиенты/сессии; безопасно вызывать в тестах."""

        if self.session is not None:
            await self.session.close()
        if self.engine is not None:
            await self.engine.dispose()
        for resource in reversed(self._resources):
            close = getattr(resource, "aclose", None) or getattr(resource, "close", None)
            if close is None:
                continue
            result = close()
            if hasattr(result, "__await__"):
                await result


def collection_name(profile: str, config_hash_value: str) -> str:
    """``rag_stand_<hash16>`` для стенда, ``rag_<hash16>`` для prod/dev."""

    prefix = "rag_stand_" if profile == "stand" else "rag_"
    return f"{prefix}{config_hash_value[:16]}"


def _worker_identity() -> str:
    return f"{socket.gethostname()}-{os.getpid()}"


def _select_manifest(settings: BearSettings) -> ModelManifest:
    try:
        return load_manifest(settings.models_manifest)
    except ConfigurationError:
        raise
    except Exception as exc:
        raise ConfigurationError("cannot load model manifest") from exc


def _entry(manifest: ModelManifest, model_id: str, role) -> ModelEntry:
    entry = manifest.get(model_id)
    if entry is None:
        raise ConfigurationError(f"manifest: unknown model {model_id!r}")
    if entry.role is not role:
        raise ConfigurationError(
            f"manifest: model {model_id!r} has role {entry.role.value!r}, "
            f"not {role.value!r}"
        )
    if not entry.enabled:
        raise ConfigurationError(f"manifest: model {model_id!r} is disabled")
    return entry


def _hash_text(value: str | None) -> str:
    if not value:
        return ""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _config_payload(settings: BearSettings, dense: ModelEntry, sparse: ModelEntry) -> dict[str, Any]:
    parser_version = os.environ.get("RAG_PARSER_VERSION", "").strip() or "unknown"
    return {
        "schema_version": 1,
        "parser_version": parser_version,
        "chunker": settings.chunking_config(),
        "dense": {
            "id": dense.id,
            "revision": dense.revision,
            "sha256": dense.sha256,
            "dimension": dense.dimension,
            "pooling": dense.pooling,
            "normalize": dense.normalize,
            "query_instruction_sha256": _hash_text(dense.query_instruction),
        },
        "sparse": {
            "id": sparse.id,
            "revision": sparse.revision,
            "sha256": sparse.sha256,
            "top_terms": settings.sparse_top_terms,
            "max_tokens": sparse.max_tokens,
            "idf": bool(sparse.idf),
        },
        "payload_schema_version": 1,
    }


def _descriptor(manifest: ModelManifest, model_id: str) -> ModelDescriptor:
    return _model_descriptor(manifest, model_id)


def _model_descriptor(manifest: ModelManifest, model_id: str) -> ModelDescriptor:
    from bear.infrastructure.models.manifest import descriptor_from_entry

    entry = manifest.get(model_id)
    if entry is None:
        raise ConfigurationError(f"manifest: unknown model {model_id!r}")
    return descriptor_from_entry(entry, available=True, loaded=False)


def _infinity_client(settings: BearSettings):
    import httpx

    if not settings.infinity_url:
        raise ConfigurationError("BEAR_INFINITY_URL is required for infinity mode")
    headers: dict[str, str] = {}
    if settings.infinity_api_key_value:
        headers["Authorization"] = f"Bearer {settings.infinity_api_key_value}"
    return httpx.AsyncClient(
        base_url=settings.infinity_url,
        headers=headers,
        timeout=settings.infinity_timeout_s,
    )


def _build_models(
    settings: BearSettings,
    resolver: ModelResolver,
    manifest: ModelManifest,
):
    dense_entry = _entry(manifest, settings.dense_model_id, _role("dense"))
    sparse_entry = _entry(manifest, settings.sparse_model_id, _role("sparse"))
    dense_descriptor = _descriptor(manifest, dense_entry.id)
    sparse_descriptor = _descriptor(manifest, sparse_entry.id)
    resources: list[Any] = []

    if settings.embedding_mode == "infinity":
        client = _infinity_client(settings)
        resources.append(client)
        embedding: EmbeddingProvider = InfinityEmbeddingProvider(
            client,
            model=dense_entry.model_name or dense_entry.id,
            descriptor=dense_descriptor,
            timeout_s=settings.infinity_timeout_s,
            max_retries=settings.infinity_max_retries,
            retry_backoff_s=settings.infinity_retry_backoff_s,
        )
    else:
        embedding = LocalEmbeddingProvider(resolver, dense_entry.id)

    if settings.sparse_mode == "infinity":
        client = _infinity_client(settings)
        resources.append(client)
        sparse: SparseEncoder = InfinitySparseEncoder(
            client,
            model=sparse_entry.model_name or sparse_entry.id,
            descriptor=sparse_descriptor,
            timeout_s=settings.infinity_timeout_s,
            max_retries=settings.infinity_max_retries,
            retry_backoff_s=settings.infinity_retry_backoff_s,
        )
    else:
        sparse = LocalSparseEncoder(resolver, sparse_entry.id)

    reranker: Reranker | None
    if settings.rerank_mode == "none":
        reranker = None
    else:
        if not settings.rerank_model_id:
            raise ConfigurationError("BEAR_RERANK_MODEL_ID is required for rerank")
        rerank_entry = _entry(manifest, settings.rerank_model_id, _role("rerank"))
        if settings.rerank_mode == "infinity":
            client = _infinity_client(settings)
            resources.append(client)
            reranker = InfinityReranker(
                client,
                model=rerank_entry.model_name or rerank_entry.id,
                descriptor=_descriptor(manifest, rerank_entry.id),
                timeout_s=settings.infinity_timeout_s,
                max_retries=settings.infinity_max_retries,
                retry_backoff_s=settings.infinity_retry_backoff_s,
            )
        else:
            reranker = LocalReranker(resolver, rerank_entry.id)

    return embedding, sparse, reranker, dense_descriptor, sparse_descriptor, resources


def _role(name: str):
    from bear.domain.enums import ModelRole

    return ModelRole(name)


async def _ensure_once(vector: VectorIndex, spec: CollectionSpec) -> None:
    await vector.ensure_collection(spec)


def _build_qdrant(settings: BearSettings, spec: CollectionSpec):
    try:
        if settings.qdrant_mode == "server":
            from qdrant_client import AsyncQdrantClient

            client: Any = AsyncQdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key_value,
                timeout=int(settings.infinity_timeout_s),
            )
        else:
            from qdrant_client import QdrantClient

            client = QdrantClient(location=settings.qdrant_local_path or ":memory:")
    except Exception as exc:
        from bear.domain.errors import VectorStoreUnavailableError

        raise VectorStoreUnavailableError("cannot initialise Qdrant client") from exc

    from bear.infrastructure.vector.qdrant import QdrantVectorIndex

    return QdrantVectorIndex(client, spec.name, spec), client


def _build_redis(settings: BearSettings):
    if not settings.redis_dsn:
        raise ConfigurationError("BEAR_REDIS_URL is required")
    try:
        from redis.asyncio import Redis

        client = Redis.from_url(settings.redis_dsn, decode_responses=False)
    except Exception as exc:
        raise ConfigurationError("cannot initialise Redis client") from exc
    return client


def _build_postgres(settings: BearSettings):
    dsn = settings.database_dsn
    if not dsn:
        raise ConfigurationError("BEAR_DATABASE_URL is required")
    if dsn.startswith("postgresql://"):
        dsn = "postgresql+asyncpg://" + dsn[len("postgresql://") :]
    elif dsn.startswith("postgres://"):
        dsn = "postgresql+asyncpg://" + dsn[len("postgres://") :]
    try:
        from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

        engine = create_async_engine(dsn, pool_pre_ping=True)
        session_factory = async_sessionmaker(engine, expire_on_commit=False)
        session = session_factory()
    except Exception as exc:
        raise ConfigurationError("cannot initialise PostgreSQL engine") from exc
    from bear.infrastructure.persistence.postgresql.repositories import (
        build_postgres_repositories,
    )

    return build_postgres_repositories(session), session, engine, session_factory


def _build_memory_services(settings: BearSettings, manifest, resolver, spec, config_hash_value):
    repositories = build_memory_repositories()
    storage = InMemoryObjectStorage(bucket=settings.s3_bucket)
    publisher = InMemoryStreamsPublisher(
        stream=settings.redis_stream,
        group=settings.redis_consumer_group,
        consumer=_worker_identity(),
        dlq_stream=settings.redis_dlq_stream,
    )
    cache = InMemoryCacheStore()
    vector = InMemoryVectorIndex(spec.name, spec)
    embedding, sparse, reranker, dense_desc, sparse_desc, resources = _build_models(
        settings, resolver, manifest
    )
    authentication = DevAuthenticationProvider(repositories.user)
    if settings.acl_mode == "allow_all":
        authorization: AuthorizationProvider = AllowAllAuthorization()
    else:
        authorization = AuthorizationService(
            repositories.membership,
            repositories.document,
        )
    return Services(
        settings=settings,
        repositories=repositories,
        storage=cast(ObjectStorage, storage),
        publisher=publisher,
        cache=cache,
        vector=vector,
        embedding=embedding,
        sparse=sparse,
        reranker=reranker,
        authentication=authentication,
        authorization=authorization,
        parser=RagParserDocumentParser(),
        chunking_factory=ChunkingStrategyFactory(
            embedding_provider=embedding,
            defaults=settings.chunking_config(),
        ),
        resolver=resolver,
        collection_spec=spec,
        collection_name=spec.name,
        config_hash=config_hash_value,
        dense_descriptor=dense_desc,
        sparse_descriptor=sparse_desc,
        ingestion_stream=publisher,
        _resources=resources,
    )


def _build_prod_services(settings: BearSettings, manifest, resolver, spec, config_hash_value):
    repositories, session, engine, session_factory = _build_postgres(settings)
    storage = MinioObjectStorage.from_settings(settings)
    redis_client = _build_redis(settings)
    publisher = RedisStreamsPublisher(redis_client, stream=settings.redis_stream)
    ingestion_stream = RedisJobStream(
        redis_client,
        stream=settings.redis_stream,
        dlq_stream=settings.redis_dlq_stream,
        group=settings.redis_consumer_group,
        consumer=_worker_identity(),
    )
    cache = RedisCacheStore(redis_client)
    vector, qdrant_client = _build_qdrant(settings, spec)
    embedding, sparse, reranker, dense_desc, sparse_desc, resources = _build_models(
        settings, resolver, manifest
    )
    authentication: AuthenticationProvider
    if settings.auth_mode == "oidc":
        authentication = OidcAuthenticationProvider()
    else:
        authentication = DevAuthenticationProvider(repositories.user)
    authorization: AuthorizationProvider = AuthorizationService(
        repositories.membership,
        repositories.document,
    )
    resources.extend([redis_client, qdrant_client])
    return Services(
        settings=settings,
        repositories=repositories,
        storage=cast(ObjectStorage, storage),
        publisher=publisher,
        cache=cache,
        vector=vector,
        embedding=embedding,
        sparse=sparse,
        reranker=reranker,
        authentication=authentication,
        authorization=authorization,
        parser=RagParserDocumentParser(),
        chunking_factory=ChunkingStrategyFactory(
            embedding_provider=embedding,
            defaults=settings.chunking_config(),
        ),
        resolver=resolver,
        collection_spec=spec,
        collection_name=spec.name,
        config_hash=config_hash_value,
        dense_descriptor=dense_desc,
        sparse_descriptor=sparse_desc,
        session_factory=session_factory,
        session=session,
        engine=engine,
        ingestion_stream=ingestion_stream,
        _resources=resources,
    )


async def build_services(settings: BearSettings) -> Services:
    """Собирает граф адаптеров по профилю и один раз создаёт коллекцию."""

    if settings.profile not in {"stand", "dev", "prod"}:
        raise ConfigurationError(
            f"profile: unsupported value {settings.profile!r}; "
            "expected one of dev, prod, stand"
        )
    if settings.acl_mode == "allow_all" and settings.profile == "prod":
        raise ConfigurationError("AllowAllAuthorization is only allowed in stand/dev")
    if (
        settings.profile == "prod"
        and settings.auth_mode != "oidc"
        and not settings.allow_dev_auth
    ):
        # Дублирует валидатор BearSettings: страхует от подмены настроек
        # (object.__setattr__) и не даёт prod тихо использовать X-User-Id.
        raise ConfigurationError(
            "prod requires auth_mode=oidc; set BEAR_ALLOW_DEV_AUTH=1 "
            "explicitly for test prod stands"
        )

    manifest = _select_manifest(settings)
    dense = _entry(manifest, settings.dense_model_id, _role("dense"))
    sparse = _entry(manifest, settings.sparse_model_id, _role("sparse"))
    if dense.dimension is None or dense.dimension <= 0:
        raise ConfigurationError(
            f"manifest: dense model {dense.id!r} has no dimension"
        )
    payload = _config_payload(settings, dense, sparse)
    hash_value = config_hash(payload)
    name = collection_name(settings.profile, hash_value)
    spec = CollectionSpec(
        name=name,
        dense_dimension=int(dense.dimension),
        sparse=True,
        config_hash=hash_value,
        dense_model_id=dense.id,
        sparse_model_id=sparse.id,
    )
    resolver = ModelResolver(
        manifest, ModelRuntimeSettings(device=cast(Any, settings.model_device))
    )

    if settings.profile in {"stand", "dev"}:
        services = _build_memory_services(
            settings, manifest, resolver, spec, hash_value
        )
    elif settings.profile == "prod":
        services = _build_prod_services(
            settings, manifest, resolver, spec, hash_value
        )
    else:  # pragma: no cover - защищено выше
        raise ConfigurationError(f"profile: unsupported value {settings.profile!r}")

    await _ensure_once(services.vector, spec)
    return services


def build_process_document_use_case(services: Services) -> ProcessDocumentUseCase:
    """Собирает use case ингестии из готового графа адаптеров."""

    repositories = services.repositories
    return ProcessDocumentUseCase(
        repositories.document,
        repositories.chunk,
        repositories.job,
        services.storage,
        services.parser,
        services.chunking_factory,
        None,
        services.embedding,
        services.sparse,
        services.vector,
        services.resolver,
        services.settings,
        configs=repositories.retrieval_config,
        objects=repositories.object,
    )


def build_ingestion_worker(services: Services) -> IngestionWorker:
    """Собирает worker поверх графа: PG job-ы, stream и use case."""

    stream: Any = services.ingestion_stream or services.publisher
    settings = services.settings
    return IngestionWorker(
        processor=build_process_document_use_case(services),
        jobs=services.repositories.job,
        documents=services.repositories.document,
        stream=stream,
        worker_id=_worker_identity(),
        group=settings.redis_consumer_group,
        max_attempts=settings.worker_max_attempts,
        retry_backoff_s=settings.worker_retry_backoff_s,
        claim_idle_ms=settings.worker_claim_idle_ms,
        read_count=settings.worker_read_count,
        poll_timeout_ms=settings.worker_poll_timeout_ms,
    )
