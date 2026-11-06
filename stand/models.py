"""Манифест моделей → опции UI и config_hash стенда (REQ-S2, REQ-M1…M8).

Единственный источник моделей — ``configs/models.yaml``. Модуль не
импортирует torch/transformers и не выполняет сетевых вызовов:
доступность считается по локальным путям/HF-кэшу через
``entry_available``.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from bear.domain.entities import CollectionSpec, ModelDescriptor
from bear.domain.enums import ModelRole
from bear.domain.errors import ConfigurationError
from bear.domain.retrieval import config_hash as calculate_config_hash
from bear.infrastructure.config import BearSettings
from bear.infrastructure.models.manifest import (
    ModelEntry,
    ModelManifest,
    entry_available,
    load_manifest,
)
from stand.state import StandConfig

__all__ = [
    "CHUNKING_STRATEGIES",
    "ConfigResolution",
    "ModelOption",
    "collection_name",
    "config_hash_value",
    "config_payload",
    "default_config",
    "load_manifest",
    "manifest_options",
    "parser_version",
    "resolve_config",
    "run_id_for",
    "select_option",
    "selectable_options",
]

CHUNKING_STRATEGIES: tuple[str, ...] = (
    "none",
    "fixed",
    "sentence",
    "semantic",
    "recursive",
)

_RERANK_NONE = "__none__"
"""Служебное значение UI: реранк выключен."""


@dataclass(frozen=True, slots=True)
class ModelOption:
    """Опция выбора модели в UI (REQ-M8: available/enabled/loaded)."""

    id: str
    role: ModelRole
    label: str
    provider: str
    available: bool
    enabled: bool
    loaded: bool = False
    dimension: int | None = None
    reason: str = ""

    @property
    def selectable(self) -> bool:
        return self.available and self.enabled


@dataclass(frozen=True, slots=True)
class ConfigResolution:
    """Конфигурация + вычисленные hash/collection/run_id и записи манифеста."""

    config: StandConfig
    payload: Mapping[str, Any]
    config_hash: str
    collection: str
    run_id: str
    dense: ModelEntry
    sparse: ModelEntry
    rerank: ModelEntry | None


def parser_version() -> str:
    """``RAG_PARSER_VERSION`` → ``rag_parser.__version__`` → ``"unknown"``."""

    value = os.environ.get("RAG_PARSER_VERSION", "").strip()
    if value:
        return value
    try:  # pragma: no cover - зависит от установленного пакета
        import rag_parser

        version = getattr(rag_parser, "__version__", None)
        return str(version) if version else "unknown"
    except Exception:  # noqa: BLE001 - версия не должна ломать стенд
        return "unknown"


def _loaded_ids(resolver: Any | None) -> frozenset[str]:
    if resolver is None:
        return frozenset()
    try:
        descriptors = resolver.descriptors()
    except Exception:  # noqa: BLE001 - статус не должен ломать UI
        return frozenset()
    return frozenset(
        descriptor.id
        for descriptor in descriptors
        if isinstance(descriptor, ModelDescriptor) and descriptor.loaded
    )


def _option(entry: ModelEntry, loaded_ids: frozenset[str]) -> ModelOption:
    available = entry_available(entry)
    reason = ""
    if not entry.enabled:
        reason = "отключена в манифесте"
    elif not available:
        reason = "веса/путь недоступны локально"
    suffix = ""
    if entry.dimension:
        suffix = f", dim={entry.dimension}"
    label = f"{entry.id} ({entry.provider}{suffix})"
    if reason:
        label = f"⛔ {label} — {reason}"
    elif entry.id in loaded_ids:
        label = f"✅ {label} — загружена"
    else:
        label = f"✓ {label}"
    return ModelOption(
        id=entry.id,
        role=entry.role,
        label=label,
        provider=entry.provider,
        available=available,
        enabled=entry.enabled,
        loaded=entry.id in loaded_ids,
        dimension=entry.dimension,
        reason=reason,
    )


def manifest_options(
    manifest: ModelManifest,
    resolver: Any | None = None,
) -> dict[ModelRole, tuple[ModelOption, ...]]:
    """Все записи манифеста по ролям (включая недоступные — они помечены)."""

    loaded_ids = _loaded_ids(resolver)
    return {
        role: tuple(
            _option(entry, loaded_ids) for entry in manifest.by_role(role, enabled_only=False)
        )
        for role in (ModelRole.DENSE, ModelRole.SPARSE, ModelRole.RERANK)
    }


def selectable_options(options: Sequence[ModelOption]) -> tuple[ModelOption, ...]:
    """Только доступные и включённые модели — их можно предлагать в selectbox."""

    return tuple(option for option in options if option.selectable)


def select_option(
    options: Sequence[ModelOption],
    requested_id: str | None,
    *,
    field: str = "model",
    allow_none: bool = False,
) -> ModelOption | None:
    if requested_id in (None, "", _RERANK_NONE):
        if allow_none:
            return None
        raise ConfigurationError(f"{field}: модель не выбрана")
    for option in options:
        if option.id != requested_id:
            continue
        if not option.enabled:
            raise ConfigurationError(f"{field}: модель {requested_id!r} отключена в манифесте")
        if not option.available:
            raise ConfigurationError(
                f"{field}: модель {requested_id!r} недоступна локально"
            )
        return option
    raise ConfigurationError(f"{field}: неизвестная модель {requested_id!r}")


def default_config(
    manifest: ModelManifest,
    settings: BearSettings | None = None,
    *,
    resolver: Any | None = None,
) -> StandConfig:
    """Дефолты из ``BearSettings`` с откатом на первую доступную модель."""

    settings = settings or BearSettings(profile="stand", acl_mode="allow_all")
    options = manifest_options(manifest, resolver)

    def _choose(role: ModelRole, preferred: str | None) -> ModelOption:
        selectable = selectable_options(options[role])
        if not selectable:
            raise ConfigurationError(f"manifest: no available models for role {role.value}")
        for option in selectable:
            if option.id == preferred:
                return option
        return selectable[0]

    dense = _choose(ModelRole.DENSE, settings.dense_model_id)
    sparse = _choose(ModelRole.SPARSE, settings.sparse_model_id)
    rerank_selectable = selectable_options(options[ModelRole.RERANK])
    rerank: ModelOption | None = None
    if settings.rerank_model_id:
        for option in rerank_selectable:
            if option.id == settings.rerank_model_id:
                rerank = option
                break
    if rerank is None and rerank_selectable:
        rerank = rerank_selectable[0]

    strategy = settings.chunking_strategy
    if strategy not in CHUNKING_STRATEGIES:
        strategy = "recursive"
    return StandConfig(
        dense_model_id=dense.id,
        sparse_model_id=sparse.id,
        rerank_model_id=None if rerank is None else rerank.id,
        chunking_strategy=strategy,
        chunk_size=settings.chunk_size,
        overlap=settings.chunk_overlap,
        threshold=settings.chunk_threshold,
        sparse_top_terms=settings.sparse_top_terms,
    )


def _hash_text(value: str | None) -> str:
    if not value:
        return ""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _entry(manifest: ModelManifest, model_id: str, role: ModelRole) -> ModelEntry:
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


def config_payload(
    config: StandConfig,
    manifest: ModelManifest,
    *,
    parser: str | None = None,
) -> dict[str, Any]:
    """Canonical JSON конфигурации коллекции (Приложение F ТЗ)."""

    dense = _entry(manifest, config.dense_model_id, ModelRole.DENSE)
    sparse = _entry(manifest, config.sparse_model_id, ModelRole.SPARSE)
    payload: dict[str, Any] = {
        "schema_version": 1,
        "parser_version": parser if parser is not None else parser_version(),
        "chunker": {
            "strategy": config.chunking_strategy,
            "chunk_size": config.chunk_size,
            "overlap": config.overlap,
            "threshold": config.threshold,
            "breadcrumb_max_depth": 2,
            "table_row_policy": "one_row",
        },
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
            "top_terms": config.sparse_top_terms,
            "max_tokens": sparse.max_tokens,
            "idf": bool(sparse.idf),
        },
        "payload_schema_version": 1,
    }
    return payload


def config_hash_value(
    config: StandConfig,
    manifest: ModelManifest,
    *,
    parser: str | None = None,
) -> str:
    return calculate_config_hash(config_payload(config, manifest, parser=parser))


def collection_name(config_hash: str) -> str:
    """``rag_stand_<hash16>`` (Приложение C.2)."""

    value = str(config_hash).strip().lower()
    if len(value) < 16:
        raise ConfigurationError(
            "collection config hash must contain at least 16 hex characters"
        )
    return f"rag_stand_{value[:16]}"


def run_id_for(config_hash: str) -> str:
    """Детерминированный UUID run_id/space_id из конфигурации.

    UUID обязателен: ``SearchService`` валидирует ``space_id`` как UUID.
    Смена конфигурации → другой hash → другой run_id.
    """

    value = str(config_hash).strip().lower()
    if len(value) < 16:
        raise ConfigurationError(
            "run config hash must contain at least 16 hex characters"
        )
    from uuid import NAMESPACE_URL, uuid5

    return str(uuid5(NAMESPACE_URL, f"bear-stand:{value}"))


def resolve_config(
    config: StandConfig,
    manifest: ModelManifest,
    *,
    parser: str | None = None,
    require_available: bool = True,
) -> ConfigResolution:
    """Полная резолюция конфигурации: hash, коллекция, run_id, записи."""

    dense = _entry(manifest, config.dense_model_id, ModelRole.DENSE)
    sparse = _entry(manifest, config.sparse_model_id, ModelRole.SPARSE)
    rerank = (
        None
        if config.rerank_model_id in (None, "")
        else _entry(manifest, config.rerank_model_id, ModelRole.RERANK)
    )
    if require_available:
        for entry in (dense, sparse, rerank):
            if entry is None:
                continue
            if not entry_available(entry):
                raise ConfigurationError(
                    f"model {entry.id!r} is not available locally"
                )
    payload = config_payload(config, manifest, parser=parser)
    hash_value = calculate_config_hash(payload)
    return ConfigResolution(
        config=config,
        payload=payload,
        config_hash=hash_value,
        collection=collection_name(hash_value),
        run_id=run_id_for(hash_value),
        dense=dense,
        sparse=sparse,
        rerank=rerank,
    )


def collection_spec(
    resolution: ConfigResolution,
    *,
    distance: str = "Cosine",
) -> CollectionSpec:
    """CollectionSpec для ``QdrantVectorIndex.ensure_collection``."""

    dimension = resolution.dense.dimension
    if dimension is None or dimension <= 0:
        raise ConfigurationError("dense model dimension must be positive")
    return CollectionSpec(
        name=resolution.collection,
        dense_dimension=dimension,
        sparse=True,
        distance=distance,
        config_hash=resolution.config_hash,
        payload_schema_version=1,
        dense_model_id=resolution.dense.id,
        sparse_model_id=resolution.sparse.id,
    )
