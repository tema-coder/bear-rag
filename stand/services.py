"""Сборка графа стенда без PostgreSQL/MinIO/Redis (REQ-S18).

Граф: ``ModelResolver`` + ленивые локальные провайдеры + ``QdrantVectorIndex``
+ ``QdrantChunkRepository`` + ``AllowAllAuthorization`` + синтетический
``SYSTEM_ADMIN``. Qdrant-клиент создаётся только при явном ``build_services``;
импорт модуля не подключается ни к одной внешней системе.

Секреты не логируются. Профиль всегда ``stand``; PG/MinIO/Redis-адаптеры
здесь не импортируются.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast
from uuid import NAMESPACE_URL, UUID, uuid5

from bear.application.search import SearchService
from bear.domain.dto import RetrievalScope, SearchResponse
from bear.domain.entities import ModelDescriptor, User
from bear.domain.enums import ModelRole, Role
from bear.domain.errors import ConfigurationError
from bear.infrastructure.auth.authorization import AllowAllAuthorization
from bear.infrastructure.config import BearSettings
from bear.infrastructure.embeddings.local import (
    LocalEmbeddingProvider,
    LocalReranker,
    LocalSparseEncoder,
)
from bear.infrastructure.models.config import ModelRuntimeSettings
from bear.infrastructure.models.manifest import ModelManifest, load_manifest
from bear.infrastructure.models.resolver import ModelResolver
from bear.infrastructure.persistence.qdrant_chunks import QdrantChunkRepository
from bear.infrastructure.vector.qdrant import QdrantVectorIndex
from stand.models import (
    ConfigResolution,
    collection_spec,
    manifest_options,
    resolve_config,
)
from stand.state import StandConfig, StandState

__all__ = [
    "DEFAULT_QDRANT_URL",
    "MODEL_DEVICE_ENV",
    "SUPPORTED_MODEL_DEVICES",
    "StandServices",
    "build_services",
    "create_qdrant_client",
    "model_runtime_settings",
    "scope_for",
    "synthetic_user",
]

DEFAULT_QDRANT_URL = "http://127.0.0.1:6333"
STAND_ADMIN_SUBJECT = "stand-admin"
STAND_ADMIN_ID = uuid5(NAMESPACE_URL, "bear-stand:stand-admin")

#: Env-переключатель устройства моделей стенда (REQ-S17).
MODEL_DEVICE_ENV = "BEAR_MODEL_DEVICE"
SUPPORTED_MODEL_DEVICES: tuple[str, ...] = ("auto", "cpu", "cuda", "mps")
DEFAULT_MODEL_DEVICE = "auto"


def model_runtime_settings(
    environ: Mapping[str, str] | None = None,
) -> ModelRuntimeSettings:
    """Настройки рантайма моделей из env; невалидный device — ``ConfigurationError``.

    Даёт штатный CPU-режим стенда: ``BEAR_MODEL_DEVICE=cpu streamlit run stand/app.py``.
    ``auto`` выбирает CUDA → MPS → CPU, ``mps`` — GPU на Apple Silicon.
    """

    source = os.environ if environ is None else environ
    raw = str(source.get(MODEL_DEVICE_ENV) or DEFAULT_MODEL_DEVICE).strip().lower()
    if raw not in SUPPORTED_MODEL_DEVICES:
        raise ConfigurationError(
            f"{MODEL_DEVICE_ENV}: unsupported value {raw!r}; expected one of "
            + ", ".join(SUPPORTED_MODEL_DEVICES)
        )
    return ModelRuntimeSettings(device=cast(Any, raw))



def synthetic_user() -> User:
    """Локальный SYSTEM_ADMIN только для стенда (REQ-S18)."""

    return User(
        external_subject=STAND_ADMIN_SUBJECT,
        email=None,
        display_name="Stand Admin",
        id=STAND_ADMIN_ID,
        metadata={"role": Role.SYSTEM_ADMIN, "local_only": True},
    )


def scope_for(
    run_id: str,
    *,
    tenant_id: str = "stand",
    document_id: UUID | None = None,
    document_version: int | None = None,
    block_types: Sequence[str] = (),
) -> RetrievalScope:
    return RetrievalScope(
        tenant_id=tenant_id,
        space_id=run_id,
        document_id=document_id,
        document_version=document_version,
        block_types=tuple(block_types),
    )


def create_qdrant_client(settings: BearSettings | None = None) -> Any:
    """Создаёт Qdrant-клиент (без сетевого запроса на этом шаге)."""

    settings = settings or BearSettings(profile="stand", acl_mode="allow_all")
    if settings.qdrant_mode == "local":
        from qdrant_client import QdrantClient

        return QdrantClient(location=settings.qdrant_local_path or ":memory:")

    from qdrant_client import AsyncQdrantClient

    url = (settings.qdrant_url or os.environ.get("QDRANT_URL") or DEFAULT_QDRANT_URL).strip()
    api_key = settings.qdrant_api_key_value or os.environ.get("QDRANT_API_KEY")
    return AsyncQdrantClient(
        url=url,
        api_key=api_key or None,
        timeout=int(float(os.environ.get("QDRANT_TIMEOUT", "10"))),
    )


@dataclass(frozen=True, slots=True)
class StandServices:
    """Готовый граф стенда; все внешние вызовы — ленивые."""

    settings: BearSettings
    manifest: ModelManifest
    resolver: ModelResolver
    resolution: ConfigResolution
    index: QdrantVectorIndex
    chunks: QdrantChunkRepository
    embedding: Any
    sparse: Any
    reranker: Any
    authorization: AllowAllAuthorization
    user: User
    search_service: SearchService
    qdrant: Any
    tenant_id: str = "stand"

    @property
    def run_id(self) -> str:
        return self.resolution.run_id

    @property
    def config(self) -> StandConfig:
        return self.resolution.config

    @property
    def config_hash(self) -> str:
        return self.resolution.config_hash

    @property
    def collection(self) -> str:
        return self.resolution.collection

    @property
    def qdrant_target(self) -> str:
        if self.settings.qdrant_mode == "local":
            target = self.settings.qdrant_local_path or ":memory:"
        else:
            target = (
                self.settings.qdrant_url
                or os.environ.get("QDRANT_URL")
                or DEFAULT_QDRANT_URL
            )
        from stand.runs import redact_secrets

        return str(redact_secrets(target))

    def models(self) -> Mapping[ModelRole, tuple[Any, ...]]:
        return manifest_options(self.manifest, self.resolver)

    def descriptors(self) -> tuple[ModelDescriptor, ...]:
        return tuple(self.resolver.descriptors())

    def unload_models(self) -> int:
        """Освобождает память: ``resolver.unload_all()`` (REQ-S17)."""

        return int(self.resolver.unload_all())

    async def check_qdrant(self) -> str:
        """Возвращает человекочитаемый статус Qdrant без traceback/секретов."""

        try:
            import inspect

            result = self.qdrant.get_collections()
            collections = await result if inspect.isawaitable(result) else result
        except Exception as exc:  # noqa: BLE001 - статус не должен падать
            return f"недоступен ({type(exc).__name__})"
        count = len(getattr(collections, "collections", ()) or ())
        return f"ok, коллекций: {count}"

    async def search(
        self,
        query: str,
        *,
        run_id: str | None = None,
        document_id: UUID | None = None,
        document_version: int | None = None,
        block_types: Sequence[str] = (),
        top_k: int | None = None,
        prefetch: int | None = None,
        rerank_candidates: int | None = None,
        use_rerank: bool = True,
        include_diagnostics: bool = True,
    ) -> SearchResponse:
        """Поиск от имени SYNTHETIC SYSTEM_ADMIN; диагностика включена."""

        scope = scope_for(
            run_id or self.run_id,
            tenant_id=self.tenant_id,
            document_id=document_id,
            document_version=document_version,
            block_types=block_types,
        )
        return await self.search_service.search(
            self.user,
            query,
            scope,
            top_k=top_k,
            prefetch=prefetch,
            rerank_candidates=rerank_candidates,
            use_rerank=use_rerank,
            include_diagnostics=include_diagnostics,
        )


def build_services(
    config: StandConfig | StandState,
    *,
    manifest: ModelManifest | None = None,
    settings: BearSettings | None = None,
    resolver: ModelResolver | None = None,
    qdrant_client: Any | None = None,
    run_id: str | None = None,
) -> StandServices:
    """Собирает граф стенда; внешние клиенты создаются явно, не при импорте."""

    if isinstance(config, StandState):
        run_id = run_id or config.run_id
        config = config.config
    settings = settings or BearSettings(profile="stand", acl_mode="allow_all")
    manifest = manifest or load_manifest(settings.models_manifest)
    resolution = resolve_config(config, manifest)
    if run_id is not None:
        from stand.runs import normalize_run_id

        resolution = ConfigResolution(
            config=resolution.config,
            payload=resolution.payload,
            config_hash=resolution.config_hash,
            collection=resolution.collection,
            run_id=normalize_run_id(run_id),
            dense=resolution.dense,
            sparse=resolution.sparse,
            rerank=resolution.rerank,
        )
    resolver = resolver or ModelResolver(manifest, model_runtime_settings())
    qdrant = qdrant_client if qdrant_client is not None else create_qdrant_client(settings)
    spec = collection_spec(resolution)
    index = QdrantVectorIndex(qdrant, resolution.collection, spec)
    chunks = QdrantChunkRepository(
        index,
        tenant_id="stand",
        space_id=resolution.run_id,
    )
    embedding = LocalEmbeddingProvider(resolver, resolution.dense.id)
    sparse = LocalSparseEncoder(resolver, resolution.sparse.id)
    reranker = (
        None
        if resolution.rerank is None
        else LocalReranker(resolver, resolution.rerank.id)
    )
    authorization = AllowAllAuthorization()
    user = synthetic_user()
    search_service = SearchService(
        embedding=embedding,
        sparse=sparse,
        reranker=reranker,
        index=index,
        chunks=cast(Any, chunks),
        auth=authorization,
        settings=settings,
    )
    return StandServices(
        settings=settings,
        manifest=manifest,
        resolver=resolver,
        resolution=resolution,
        index=index,
        chunks=chunks,
        embedding=embedding,
        sparse=sparse,
        reranker=reranker,
        authorization=authorization,
        user=user,
        search_service=search_service,
        qdrant=qdrant,
    )
