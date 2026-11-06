"""``ModelResolver``: провайдеры по ``model_id`` с LRU-1 на роль (REQ-M7).

Одновременно загружена максимум одна dense, одна sparse и одна rerank-модель.
Переключение id в роли выгружает предыдущую модель (сброс ссылок,
``gc.collect()``, ``torch.cuda.empty_cache()`` при уже импортированном torch).
"""

from __future__ import annotations

import gc
import sys
import threading
from pathlib import Path

from bear.domain.entities import ModelDescriptor
from bear.domain.enums import ModelRole
from bear.domain.errors import ConfigurationError, ModelUnavailableError
from bear.domain.ports import EmbeddingProvider, Reranker, SparseEncoder

from .config import ModelRuntimeSettings
from .dense_hf import HFDenseEmbedding
from .manifest import (
    REPO_ROOT,
    ModelEntry,
    ModelManifest,
    descriptor_from_entry,
    entry_available,
)
from .rerank_qwen3 import Qwen3Reranker
from .sparse_milco import MilcoSparseEncoder
from .sparse_opensearch import LexicalSparseEncoder, OpenSearchSparseEncoder
from .stubs import StubDenseEmbedding, StubReranker, StubSparseEncoder

__all__ = ["ModelResolver"]

ModelProvider = EmbeddingProvider | SparseEncoder | Reranker


def _as_role(role: ModelRole | str) -> ModelRole:
    if isinstance(role, ModelRole):
        return role
    try:
        return ModelRole(str(role))
    except ValueError as exc:
        raise ConfigurationError(f"role: unsupported role {role!r}") from exc


class ModelResolver:
    """Строит провайдеров по манифесту и кэширует по одному на роль."""

    def __init__(
        self,
        manifest: ModelManifest,
        settings: ModelRuntimeSettings | None = None,
        *,
        repo_root: str | Path | None = None,
        hf_cache_dir: str | Path | None = None,
    ) -> None:
        self._manifest = manifest
        self._settings = settings or ModelRuntimeSettings()
        self._repo_root = Path(repo_root) if repo_root is not None else REPO_ROOT
        self._hf_cache_dir = hf_cache_dir
        self._lock = threading.RLock()
        self._cache: dict[ModelRole, tuple[str, ModelProvider]] = {}

    @property
    def manifest(self) -> ModelManifest:
        return self._manifest

    @property
    def settings(self) -> ModelRuntimeSettings:
        return self._settings

    # --- публичный API -------------------------------------------------- #
    def resolve_dense(self, model_id: str) -> EmbeddingProvider:
        provider = self._resolve(model_id, ModelRole.DENSE)
        if not isinstance(provider, EmbeddingProvider):
            raise ConfigurationError(
                f"provider: {model_id!r} does not implement EmbeddingProvider"
            )
        return provider

    def resolve_sparse(self, model_id: str) -> SparseEncoder:
        provider = self._resolve(model_id, ModelRole.SPARSE)
        if not isinstance(provider, SparseEncoder):
            raise ConfigurationError(
                f"provider: {model_id!r} does not implement SparseEncoder"
            )
        return provider

    def resolve_reranker(self, model_id: str) -> Reranker:
        provider = self._resolve(model_id, ModelRole.RERANK)
        if not isinstance(provider, Reranker):
            raise ConfigurationError(
                f"provider: {model_id!r} does not implement Reranker"
            )
        return provider

    def unload(self, role: ModelRole | str) -> bool:
        """Выгружает модель роли; ``True``, если что-то было загружено."""
        target = _as_role(role)
        with self._lock:
            if target not in self._cache:
                return False
            self._drop(target)
            return True

    def unload_all(self) -> int:
        """Выгружает все роли; возвращает число выгруженных моделей."""
        with self._lock:
            roles = list(self._cache)
            for role in roles:
                self._drop(role)
            return len(roles)

    def descriptors(self) -> tuple[ModelDescriptor, ...]:
        """Дескрипторы включённых моделей с ``available``/``loaded`` (REQ-M8)."""
        with self._lock:
            result: list[ModelDescriptor] = []
            for entry in self._manifest.models:
                if not entry.enabled:
                    continue
                cached = self._cache.get(entry.role)
                loaded = cached is not None and cached[0] == entry.id
                result.append(
                    descriptor_from_entry(
                        entry,
                        available=self._available(entry),
                        loaded=loaded,
                    )
                )
            return tuple(result)

    def descriptor(self, model_id: str) -> ModelDescriptor:
        entry = self._manifest.get(model_id)
        if entry is None:
            raise ConfigurationError(f"id: unknown model {model_id!r}")
        cached = self._cache.get(entry.role)
        loaded = cached is not None and cached[0] == model_id
        return descriptor_from_entry(
            entry,
            available=self._available(entry),
            loaded=loaded,
        )

    # --- внутреннее ----------------------------------------------------- #
    def _available(self, entry: ModelEntry) -> bool:
        return entry_available(
            entry,
            repo_root=self._repo_root,
            hf_cache_dir=self._hf_cache_dir,
        )

    def _resolve(self, model_id: str, role: ModelRole) -> ModelProvider:
        entry = self._manifest.get(model_id)
        if entry is None:
            raise ConfigurationError(f"id: unknown model {model_id!r}")
        if entry.role is not role:
            raise ConfigurationError(
                f"role: model {model_id!r} has role {entry.role.value!r}, "
                f"not {role.value!r}"
            )
        if not entry.enabled:
            raise ConfigurationError(f"enabled: model {model_id!r} is disabled")
        with self._lock:
            cached = self._cache.get(role)
            if cached is not None and cached[0] == model_id:
                return cached[1]
            if not self._available(entry):
                raise ModelUnavailableError(
                    f"model {model_id!r} is not available locally",
                    role=role.value,
                    model_name=model_id,
                )
            if cached is not None:
                self._drop(role)
            provider = self._build(entry)
            self._cache[role] = (model_id, provider)
            return provider

    def _build(self, entry: ModelEntry) -> ModelProvider:
        provider = entry.provider
        if provider == "stub":
            if entry.role is ModelRole.DENSE:
                return StubDenseEmbedding(entry, self._settings)
            if entry.role is ModelRole.SPARSE:
                return StubSparseEncoder(entry, self._settings)
            return StubReranker(entry, self._settings)
        if provider == "hf_transformers":
            return HFDenseEmbedding(entry, self._settings)
        if provider == "neural_sparse":
            return OpenSearchSparseEncoder(entry, self._settings)
        if provider == "milco":
            return MilcoSparseEncoder(entry, self._settings)
        if provider == "lexical":
            return LexicalSparseEncoder(entry, self._settings)
        if provider == "qwen3_reranker":
            return Qwen3Reranker(entry, self._settings)
        raise ConfigurationError(f"provider: unsupported provider {provider!r}")

    def _drop(self, role: ModelRole) -> None:
        cached = self._cache.pop(role, None)
        if cached is not None:
            provider = cached[1]
            unload = getattr(provider, "unload", None)
            if callable(unload):
                unload()
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and getattr(torch, "cuda", None) is not None:
            try:
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001, S110 - диагностика не должна падать
                pass
