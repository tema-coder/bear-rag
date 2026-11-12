"""Настройки BEAR (REQ-B9…B15, Приложение G).

``BearSettings`` читает только переменные с префиксом ``BEAR_``. Секреты
(DSN, пароли, API-ключи) объявлены как :class:`~pydantic.SecretStr` и не
попадают в ``repr``/логи. Профили ``stand``/``dev``/``prod`` не имеют
«тихого» fallback: неизвестное значение или неполный prod-конфиг дают
``ConfigurationError`` до создания клиентов внешних систем.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from bear.domain.errors import ConfigurationError

__all__ = [
    "ALLOWED_ACL_MODES",
    "ALLOWED_AUTH_MODES",
    "ALLOWED_EMBEDDING_MODES",
    "ALLOWED_MODEL_DEVICES",
    "ALLOWED_PROFILES",
    "ALLOWED_QDRANT_MODES",
    "ALLOWED_RERANK_MODES",
    "ALLOWED_SPARSE_MODES",
    "MAX_PRESIGNED_TTL_S",
    "BearSettings",
]

ALLOWED_PROFILES = frozenset({"stand", "dev", "prod"})
ALLOWED_AUTH_MODES = frozenset({"dev", "oidc"})
ALLOWED_ACL_MODES = frozenset({"enforce", "allow_all"})
ALLOWED_EMBEDDING_MODES = frozenset({"infinity", "local"})
ALLOWED_MODEL_DEVICES = frozenset({"auto", "cpu", "cuda", "mps"})
ALLOWED_SPARSE_MODES = frozenset({"infinity", "local"})
ALLOWED_RERANK_MODES = frozenset({"infinity", "local", "none"})
ALLOWED_QDRANT_MODES = frozenset({"server", "local"})

MAX_PRESIGNED_TTL_S = 900
"""Верхняя граница presigned URL (REQ-B6/B9): 15 минут."""


def _require_choice(value: str, choices: frozenset[str], field: str) -> str:
    normalized = str(value).strip().lower()
    if normalized not in choices:
        raise ConfigurationError(
            f"{field}: unsupported value {value!r}; expected one of "
            + ", ".join(sorted(choices))
        )
    return normalized


class BearSettings(BaseSettings):
    """Валидированные настройки прод-среза BEAR.

    Все поля читаются из ``BEAR_<FIELD>`` (например ``BEAR_DATABASE_URL``).
    ``extra="ignore"`` оставляет возможность держать в окружении переменные
    других контуров, не превращая их в часть контракта BEAR.
    """

    model_config = SettingsConfigDict(
        env_prefix="BEAR_",
        extra="ignore",
        frozen=True,
    )

    # --- профиль и режимы (без fallback) -------------------------------- #
    profile: str = "stand"
    auth_mode: str = "dev"
    # Явное разрешение dev-аутентификации вне dev/stand (тестовые prod-стенды).
    allow_dev_auth: bool = False
    acl_mode: str = "allow_all"
    embedding_mode: str = "local"
    sparse_mode: str = "local"
    rerank_mode: str = "none"
    qdrant_mode: str = "server"

    # --- PostgreSQL ------------------------------------------------------ #
    database_url: SecretStr | None = None

    # --- Qdrant ---------------------------------------------------------- #
    qdrant_url: str | None = None
    qdrant_api_key: SecretStr | None = None
    qdrant_local_path: str | None = None

    # --- MinIO / S3 ------------------------------------------------------ #
    s3_endpoint: str | None = None
    s3_access_key: SecretStr | None = None
    s3_secret_key: SecretStr | None = None
    s3_bucket: str = "bear"
    s3_region: str = "us-east-1"
    s3_secure: bool = False

    # --- Redis ----------------------------------------------------------- #
    redis_url: SecretStr | None = None
    redis_stream: str = "ingestion.jobs"
    redis_dlq_stream: str = "ingestion.jobs.dlq"
    redis_consumer_group: str = "bear-ingestion"

    # --- worker ---------------------------------------------------------- #
    worker_max_attempts: int = Field(default=3, ge=1, le=20)
    worker_retry_backoff_s: float = Field(default=1.0, ge=0, le=60)
    worker_claim_idle_ms: int = Field(default=30_000, ge=0, le=86_400_000)
    worker_read_count: int = Field(default=10, ge=1, le=100)
    worker_poll_timeout_ms: int = Field(default=1_000, ge=1, le=60_000)

    # --- Infinity -------------------------------------------------------- #
    infinity_url: str | None = None
    infinity_api_key: SecretStr | None = None
    infinity_timeout_s: float = Field(default=30.0, gt=0, le=600)
    infinity_max_retries: int = Field(default=2, ge=0, le=10)
    infinity_retry_backoff_s: float = Field(default=0.05, ge=0, le=10)

    # --- модели / чанкинг ------------------------------------------------ #
    models_manifest: str | None = None
    # auto: CUDA → MPS → CPU (MPS — GPU на Apple Silicon).
    model_device: str = "auto"
    dense_model_id: str = "qwen3-embedding-0.6b"
    sparse_model_id: str = "opensearch-neural-sparse-multilingual-v1"
    rerank_model_id: str | None = "qwen3-reranker-0.6b"
    chunking_strategy: str = "recursive"
    chunk_size: int = Field(default=200, gt=0)
    chunk_overlap: int = Field(default=50, ge=0)
    chunk_threshold: float | None = Field(default=None, ge=0)
    sparse_top_terms: int = Field(default=256, gt=0, le=4096)

    # --- лимиты ---------------------------------------------------------- #
    presigned_ttl_s: int = Field(default=900, ge=1, le=MAX_PRESIGNED_TTL_S)
    max_upload_bytes: int = Field(default=100 * 1024 * 1024, gt=0)
    max_chunks_per_document: int = Field(default=10_000, gt=0)
    top_k: int = Field(default=10, gt=0, le=1000)
    prefetch: int = Field(default=50, gt=0, le=10_000)
    rerank_candidates: int = Field(default=20, gt=0, le=10_000)
    rrf_k: int = Field(default=60, ge=0)

    # --- bootstrap (dev/приёмка) ---------------------------------------- #
    bootstrap_tenant_name: str = "bear-dev"
    bootstrap_space_name: str = "default"
    bootstrap_user_subject: str = "dev-admin"
    bootstrap_user_email: str | None = None
    bootstrap_user_display_name: str = "Dev Admin"

    # --- валидаторы ------------------------------------------------------ #
    @field_validator("profile")
    @classmethod
    def _validate_profile(cls, value: str) -> str:
        return _require_choice(value, ALLOWED_PROFILES, "profile")

    @field_validator("auth_mode")
    @classmethod
    def _validate_auth_mode(cls, value: str) -> str:
        return _require_choice(value, ALLOWED_AUTH_MODES, "auth_mode")

    @field_validator("acl_mode")
    @classmethod
    def _validate_acl_mode(cls, value: str) -> str:
        return _require_choice(value, ALLOWED_ACL_MODES, "acl_mode")

    @field_validator("embedding_mode")
    @classmethod
    def _validate_embedding_mode(cls, value: str) -> str:
        return _require_choice(value, ALLOWED_EMBEDDING_MODES, "embedding_mode")

    @field_validator("model_device")
    @classmethod
    def _validate_model_device(cls, value: str) -> str:
        return _require_choice(value, ALLOWED_MODEL_DEVICES, "model_device")

    @field_validator("sparse_mode")
    @classmethod
    def _validate_sparse_mode(cls, value: str) -> str:
        return _require_choice(value, ALLOWED_SPARSE_MODES, "sparse_mode")

    @field_validator("rerank_mode")
    @classmethod
    def _validate_rerank_mode(cls, value: str) -> str:
        return _require_choice(value, ALLOWED_RERANK_MODES, "rerank_mode")

    @field_validator("qdrant_mode")
    @classmethod
    def _validate_qdrant_mode(cls, value: str) -> str:
        return _require_choice(value, ALLOWED_QDRANT_MODES, "qdrant_mode")

    @field_validator("chunking_strategy")
    @classmethod
    def _validate_chunking_strategy(cls, value: str) -> str:
        normalized = str(value).strip().lower()
        allowed = frozenset({"token", "sentence", "semantic", "recursive"})
        if normalized not in allowed:
            raise ConfigurationError(
                "chunking_strategy: unsupported value "
                f"{value!r}; expected one of " + ", ".join(sorted(allowed))
            )
        return normalized

    @field_validator("chunk_size")
    @classmethod
    def _validate_chunk_size(cls, value: int) -> int:
        if value < 1:
            raise ConfigurationError("chunk_size must be >= 1")
        return value

    @model_validator(mode="after")
    def _validate_profile_contract(self) -> BearSettings:
        if self.chunk_overlap >= self.chunk_size:
            raise ConfigurationError("chunk_overlap must be smaller than chunk_size")
        if self.profile != "prod":
            return self

        # Prod: никаких «тихих» подстановок. Проверяем обязательные
        # зависимости до создания клиентов/движков.
        if self.database_url is None or not self.database_url.get_secret_value().strip():
            raise ConfigurationError("prod requires BEAR_DATABASE_URL")
        if self.qdrant_mode == "server":
            if not self.qdrant_url or not self.qdrant_url.strip():
                raise ConfigurationError("prod requires BEAR_QDRANT_URL")
        elif not self.qdrant_local_path or not self.qdrant_local_path.strip():
            raise ConfigurationError(
                "prod with qdrant_mode=local requires BEAR_QDRANT_LOCAL_PATH"
            )
        if not self.s3_endpoint or not self.s3_endpoint.strip():
            raise ConfigurationError("prod requires BEAR_S3_ENDPOINT")
        if self.s3_access_key is None or self.s3_secret_key is None:
            raise ConfigurationError(
                "prod requires BEAR_S3_ACCESS_KEY and BEAR_S3_SECRET_KEY"
            )
        if self.redis_url is None or not self.redis_url.get_secret_value().strip():
            raise ConfigurationError("prod requires BEAR_REDIS_URL")
        for mode_field in ("embedding_mode", "sparse_mode", "rerank_mode"):
            if getattr(self, mode_field) == "infinity" and not self.infinity_url:
                raise ConfigurationError(
                    f"prod with {mode_field}=infinity requires BEAR_INFINITY_URL"
                )
        if self.rerank_mode != "none" and not self.rerank_model_id:
            raise ConfigurationError(
                f"rerank_mode={self.rerank_mode} requires BEAR_RERANK_MODEL_ID"
            )
        if self.acl_mode == "allow_all":
            raise ConfigurationError(
                "acl_mode=allow_all is forbidden in prod; use acl_mode=enforce"
            )
        if self.auth_mode != "oidc" and not self.allow_dev_auth:
            raise ConfigurationError(
                "prod requires auth_mode=oidc; set BEAR_ALLOW_DEV_AUTH=1 "
                "explicitly for test prod stands"
            )
        return self

    # --- удобные геттеры (секреты не логируются) ------------------------ #
    @property
    def database_dsn(self) -> str | None:
        if self.database_url is None:
            return None
        value = self.database_url.get_secret_value().strip()
        return value or None

    @property
    def redis_dsn(self) -> str | None:
        if self.redis_url is None:
            return None
        value = self.redis_url.get_secret_value().strip()
        return value or None

    @property
    def s3_access_key_value(self) -> str | None:
        if self.s3_access_key is None:
            return None
        value = self.s3_access_key.get_secret_value().strip()
        return value or None

    @property
    def s3_secret_key_value(self) -> str | None:
        if self.s3_secret_key is None:
            return None
        value = self.s3_secret_key.get_secret_value()
        return value or None

    @property
    def qdrant_api_key_value(self) -> str | None:
        if self.qdrant_api_key is None:
            return None
        value = self.qdrant_api_key.get_secret_value()
        return value or None

    @property
    def infinity_api_key_value(self) -> str | None:
        if self.infinity_api_key is None:
            return None
        value = self.infinity_api_key.get_secret_value()
        return value or None

    def chunking_config(self) -> dict[str, Any]:
        """Canonical chunking-часть ``collection_config_hash`` (Приложение F)."""

        return {
            "strategy": self.chunking_strategy,
            "chunk_size": self.chunk_size,
            "overlap": self.chunk_overlap,
            "threshold": self.chunk_threshold,
            "breadcrumb_max_depth": 2,
            "table_row_policy": "one_row",
        }
