"""Манифест моделей ``configs/models.yaml`` (REQ-M1…M3, Приложение E).

Единственный источник списка моделей. Автоскан HF-кэша/каталогов запрещён:
доступность вычисляется только для записей манифеста.

Модуль лёгкий: ``yaml`` + ``pydantic``; ``torch``/``transformers`` не
импортируются.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from bear.domain.entities import ModelDescriptor
from bear.domain.enums import ModelRole
from bear.domain.errors import ConfigurationError

from .config import ModelRuntimeSettings
from .fingerprint import snapshot_dir

__all__ = [
    "DEFAULT_MANIFEST_PATH",
    "REPO_ROOT",
    "ModelEntry",
    "ModelManifest",
    "entry_available",
    "entry_path",
    "load_manifest",
    "manifest_path",
]

#: Корень репозитория: ``bear/infrastructure/models/manifest.py`` → 4 уровня вверх.
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST_PATH = REPO_ROOT / "configs" / "models.yaml"

_ID_PATTERN = re.compile(r"^[a-z0-9._-]+$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

#: E.3: допустимые провайдеры по ролям.
ROLE_PROVIDERS: dict[ModelRole, frozenset[str]] = {
    ModelRole.DENSE: frozenset({"hf_transformers", "stub"}),
    ModelRole.SPARSE: frozenset({"neural_sparse", "milco", "lexical", "stub"}),
    ModelRole.RERANK: frozenset({"qwen3_reranker", "stub"}),
}

#: Провайдеры, которым локальный путь не нужен (внутренние/без весов).
_INTERNAL_PROVIDERS = frozenset({"stub", "lexical"})


def manifest_path(path: str | Path | None = None) -> Path:
    """Путь к манифесту: аргумент → ``BEAR_MODELS_MANIFEST`` → дефолт."""
    import os

    if path is not None:
        return Path(path).expanduser()
    env = os.environ.get("BEAR_MODELS_MANIFEST", "").strip()
    if env:
        return Path(env).expanduser()
    return DEFAULT_MANIFEST_PATH


class ModelEntry(BaseModel):
    """Одна запись манифеста (E.1)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    role: ModelRole
    provider: str
    source: Literal["hf", "local_path"]
    model_name: str | None = None
    path: str | None = None
    revision: str | None = None
    dimension: int | None = None
    pooling: Literal["last_token", "mean", "cls"] | None = None
    normalize: bool = True
    dtype: Literal["float32", "float16"]
    max_tokens: int = Field(gt=0)
    license: str = Field(min_length=1)
    sha256: str
    query_instruction: str | None = None
    trust_remote_code: bool
    remote_code_sha256: str | None = None
    idf: bool | None = None
    enabled: bool
    notes: str | None = None

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        if not _ID_PATTERN.fullmatch(value):
            raise ValueError("id must match [a-z0-9._-]+")
        return value

    @model_validator(mode="after")
    def _validate_entry(self) -> ModelEntry:
        role = self.role
        providers = ROLE_PROVIDERS[role]
        if self.provider not in providers:
            raise ValueError(
                f"provider: {self.provider!r} is not compatible with role "
                f"{role.value!r}; expected one of: {sorted(providers)}"
            )

        # --- source / model_name / path / revision (E.1, E.4) ------------- #
        if self.source == "hf":
            if not self.model_name:
                raise ValueError("model_name: required when source='hf'")
            if not self.revision:
                raise ValueError("revision: required when source='hf'")
            if self.path is not None:
                raise ValueError("path: must be null when source='hf'")
        else:  # local_path
            if self.revision is not None:
                raise ValueError("revision: is forbidden when source='local_path'")
            if self.model_name is not None:
                raise ValueError("model_name: must be null when source='local_path'")
            if self.path is None and self.provider not in _INTERNAL_PROVIDERS:
                raise ValueError(
                    "path: required when source='local_path' and provider="
                    f"{self.provider!r}"
                )
            if self.path is not None:
                if ".." in Path(self.path).parts:
                    raise ValueError("path: must not contain '..'")
                if not self.path.strip():
                    raise ValueError("path: must not be empty")

        # --- dense-only поля (E.1) ---------------------------------------- #
        if role is ModelRole.DENSE:
            if self.dimension is None or self.dimension <= 0:
                raise ValueError("dimension: must be > 0 for dense models")
            if self.pooling is None:
                raise ValueError("pooling: required for dense models")
        else:
            if self.dimension is not None and self.dimension < 0:
                raise ValueError("dimension: must be non-negative")
            if self.pooling is not None:
                raise ValueError("pooling: only allowed for dense models")

        if self.query_instruction is not None and role is not ModelRole.DENSE:
            raise ValueError("query_instruction: only allowed for dense models")

        # --- sha256 / trust_remote_code (REQ-M2, REQ-M3) ------------------- #
        internal = self.provider in _INTERNAL_PROVIDERS
        if self.sha256 != "internal" and not _SHA256_PATTERN.fullmatch(self.sha256):
            raise ValueError(
                "sha256: must be a 64-character lowercase hex digest or 'internal'"
            )
        if self.sha256 == "internal" and not internal:
            raise ValueError("sha256: 'internal' is only allowed for stub/lexical")

        if self.trust_remote_code:
            if self.source != "local_path":
                raise ValueError(
                    "trust_remote_code: only allowed when source='local_path'"
                )
            if not self.remote_code_sha256:
                raise ValueError(
                    "remote_code_sha256: required when trust_remote_code=true"
                )
            if not _SHA256_PATTERN.fullmatch(self.remote_code_sha256):
                raise ValueError(
                    "remote_code_sha256: must be a 64-character lowercase hex digest"
                )
        elif self.remote_code_sha256 is not None:
            raise ValueError(
                "remote_code_sha256: must be null when trust_remote_code=false"
            )

        # --- idf (E.1/E.4) ------------------------------------------------ #
        if self.provider == "neural_sparse":
            if self.idf is None:
                raise ValueError("idf: required for provider 'neural_sparse'")
        elif self.idf:
            raise ValueError("idf: only supported for provider 'neural_sparse'")

        return self


class ModelManifest(BaseModel):
    """Валидированный манифест: ``schema_version`` + уникальные записи."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int
    models: tuple[ModelEntry, ...]

    @model_validator(mode="after")
    def _validate_manifest(self) -> ModelManifest:
        if self.schema_version != 1:
            raise ValueError(f"schema_version: unsupported {self.schema_version}; expected 1")
        seen: set[str] = set()
        duplicates: set[str] = set()
        for entry in self.models:
            if entry.id in seen:
                duplicates.add(entry.id)
            seen.add(entry.id)
        if duplicates:
            raise ValueError(
                "id: duplicate model ids: " + ", ".join(sorted(duplicates))
            )
        return self

    def get(self, model_id: str) -> ModelEntry | None:
        """Запись по ``id`` или ``None``."""
        for entry in self.models:
            if entry.id == model_id:
                return entry
        return None

    def by_role(self, role: ModelRole, *, enabled_only: bool = True) -> tuple[ModelEntry, ...]:
        """Записи роли в порядке манифеста."""
        return tuple(
            entry
            for entry in self.models
            if entry.role is role and (entry.enabled or not enabled_only)
        )


def _format_validation_error(path: Path, exc: ValidationError) -> str:
    """Понятное сообщение с именем поля (REQ-M2)."""
    errors = exc.errors()
    if not errors:
        return f"invalid model manifest {path}"
    first = errors[0]
    location = [str(part) for part in first.get("loc", ()) if part != "models"]
    message = str(first.get("msg", "invalid value"))
    # Model-level валидаторы кладут имя поля в начало сообщения.
    if not location or location[0].isdigit():
        field = message.split(":", 1)[0].strip() if ":" in message else "manifest"
    else:
        field = ".".join(location)
    return f"invalid model manifest {path.name}: {field}: {message}"


def load_manifest(path: str | Path | None = None) -> ModelManifest:
    """Загружает и валидирует YAML-манифест.

    Raises:
        ConfigurationError: файл отсутствует/нечитаем, YAML битый или схема
            не соответствует Приложению E (в сообщении — имя поля).
    """
    manifest_file = manifest_path(path)
    try:
        raw = manifest_file.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigurationError(
            f"manifest: cannot read model manifest {manifest_file}: {exc}"
        ) from exc
    try:
        data = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise ConfigurationError(
            f"manifest: invalid YAML in {manifest_file.name}: {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise ConfigurationError(
            f"manifest: expected a mapping with schema_version/models in {manifest_file.name}"
        )
    try:
        return ModelManifest.model_validate(data)
    except ValidationError as exc:
        raise ConfigurationError(_format_validation_error(manifest_file, exc)) from exc


def entry_path(entry: ModelEntry, *, repo_root: str | Path | None = None) -> Path | None:
    """Абсолютный путь локальной модели; ``None`` для HF/внутренних провайдеров."""
    if entry.source != "local_path" or entry.path is None:
        return None
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    candidate = Path(entry.path).expanduser()
    return candidate if candidate.is_absolute() else (root / candidate)


def entry_available(
    entry: ModelEntry,
    *,
    repo_root: str | Path | None = None,
    hf_cache_dir: str | Path | None = None,
) -> bool:
    """Доступна ли модель локально; сеть не используется (E.4).

    * ``stub``/``lexical`` без пути — доступны (внутренние, без весов);
    * ``local_path`` — каталог существует;
    * ``hf`` — в hub-кэше есть снапшот с точной ``revision``.
    """
    if entry.provider in _INTERNAL_PROVIDERS and entry.path is None:
        return True
    if entry.source == "local_path":
        path = entry_path(entry, repo_root=repo_root)
        return path is not None and path.is_dir()
    if entry.source == "hf" and entry.model_name and entry.revision:
        return (
            snapshot_dir(
                entry.model_name,
                entry.revision,
                cache_dir=hf_cache_dir,
            )
            is not None
        )
    return False


def descriptor_from_entry(
    entry: ModelEntry,
    *,
    available: bool,
    loaded: bool,
) -> ModelDescriptor:
    """Доменный ``ModelDescriptor`` из записи манифеста (REQ-M8)."""
    return ModelDescriptor(
        id=entry.id,
        role=entry.role,
        provider=entry.provider,
        source=entry.source,
        model_name=entry.model_name,
        path=entry.path,
        revision=entry.revision,
        dimension=entry.dimension,
        pooling=entry.pooling,
        normalize=entry.normalize,
        dtype=entry.dtype,
        max_tokens=entry.max_tokens,
        license=entry.license,
        sha256=entry.sha256,
        available=available,
        loaded=loaded,
        query_instruction=entry.query_instruction,
        trust_remote_code=entry.trust_remote_code,
    )


# ``ModelRuntimeSettings`` импортируется в пакете, чтобы потребители могли
# строить resolver без отдельного импорта; здесь оставлен для совместимости
# типов в ``__all__`` потребителей.
_ = ModelRuntimeSettings
