"""Тесты ENV-конфигурации векторного контура (ТЗ A.6, задача I1-T4).

Проверяем:
  * дефолты всех переменных A.6 совпадают с ТЗ (Sparse-блок адаптирован
    задачей I2-T2: дефолт ``neural_sparse`` вместо ``splade``, батч 8);
  * валидаторы отвергают неположительные размеры/батчи/лимиты/таймаут и
    недопустимые ENUM-значения (``pydantic.ValidationError`` при старте);
  * секреты ``QDRANT_API_KEY`` / ``HF_TOKEN`` не попадают в ``repr`` и
    ``model_dump`` (``pydantic.SecretStr``);
  * импорт ``rag_parser.core.config`` не тянет ``torch``/``transformers``/
    ``qdrant_client`` (subprocess-проверка).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from rag_parser.core.config import (
    DEFAULT_EMBEDDING_QUERY_INSTRUCTION,
    Settings,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

# Все переменные A.6: чистим окружение, чтобы тесты не зависели от машины.
A6_ENV_KEYS = (
    "EMBEDDING_PROVIDER",
    "EMBEDDING_MODEL_NAME",
    "EMBEDDING_REVISION",
    "EMBEDDING_DIM",
    "EMBEDDING_DEVICE",
    "EMBEDDING_DTYPE",
    "EMBEDDING_BATCH_SIZE",
    "MAX_CHUNKS_PER_DOCUMENT",
    "EMBEDDING_MAX_TOKENS",
    "EMBEDDING_QUERY_INSTRUCTION",
    "SPARSE_PROVIDER",
    "SPARSE_MODEL_NAME",
    "SPARSE_REVISION",
    "SPARSE_MAX_TOKENS",
    "SPARSE_TOP_TERMS",
    "SPARSE_BATCH_SIZE",
    "RERANKER_PROVIDER",
    "RERANKER_MODEL_NAME",
    "RERANKER_REVISION",
    "RERANKER_MAX_TOKENS",
    "RERANK_CANDIDATES",
    "SEARCH_PREFETCH_LIMIT",
    "SEARCH_TOP_K",
    "RRF_K",
    "QDRANT_MODE",
    "QDRANT_LOCAL_PATH",
    "QDRANT_URL",
    "QDRANT_API_KEY",
    "QDRANT_COLLECTION",
    "QDRANT_TIMEOUT_S",
    "QDRANT_SPARSE_IDF",
    "VECTOR_STORE",
    "DEFAULT_TENANT_ID",
    "DEFAULT_SPACE_ID",
    "DEFAULT_SESSION_ID",
    "HF_TOKEN",
    "SEMANTIC_MODEL_NAME",
)


@pytest.fixture
def make_settings(monkeypatch):
    """Фабрика ``Settings`` без .env и без переменных A.6 из окружения."""

    def _factory(**overrides) -> Settings:
        for key in A6_ENV_KEYS:
            monkeypatch.delenv(key, raising=False)
        return Settings(_env_file=None, **overrides)

    return _factory


# --------------------------------------------------------------------------- #
# Дефолты A.6
# --------------------------------------------------------------------------- #

DEFAULTS = [
    # Dense
    ("EMBEDDING_PROVIDER", "qwen3"),
    ("EMBEDDING_MODEL_NAME", "Qwen/Qwen3-Embedding-0.6B"),
    ("EMBEDDING_REVISION", ""),
    ("EMBEDDING_DIM", 1024),
    ("EMBEDDING_DEVICE", "auto"),
    ("EMBEDDING_DTYPE", "auto"),
    ("EMBEDDING_BATCH_SIZE", 32),
    ("MAX_CHUNKS_PER_DOCUMENT", 10_000),
    ("EMBEDDING_MAX_TOKENS", 8192),
    ("EMBEDDING_QUERY_INSTRUCTION", DEFAULT_EMBEDDING_QUERY_INSTRUCTION),
    # Sparse (I2-T2: дефолт — Apache-2.0 OpenSearch, не NC splade-v3)
    ("SPARSE_PROVIDER", "neural_sparse"),
    (
        "SPARSE_MODEL_NAME",
        "opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1",
    ),
    ("SPARSE_REVISION", ""),
    ("SPARSE_MAX_TOKENS", 512),
    ("SPARSE_TOP_TERMS", 256),
    ("SPARSE_BATCH_SIZE", 8),
    # Rerank
    ("RERANKER_PROVIDER", "qwen3"),
    ("RERANKER_MODEL_NAME", "Qwen/Qwen3-Reranker-0.6B"),
    ("RERANKER_REVISION", ""),
    ("RERANKER_MAX_TOKENS", 2048),
    ("RERANK_CANDIDATES", 50),
    # Search
    ("SEARCH_PREFETCH_LIMIT", 50),
    ("SEARCH_TOP_K", 10),
    ("RRF_K", 60),
    # Qdrant / store
    ("QDRANT_MODE", "server"),
    ("QDRANT_LOCAL_PATH", ""),
    ("QDRANT_URL", "http://localhost:6333"),
    ("QDRANT_COLLECTION", "rag_dev"),
    ("QDRANT_TIMEOUT_S", 10),
    ("QDRANT_SPARSE_IDF", False),
    ("VECTOR_STORE", "memory"),
    # Идентификаторы
    ("DEFAULT_TENANT_ID", "00000000-0000-0000-0000-000000000001"),
    ("DEFAULT_SPACE_ID", "00000000-0000-0000-0000-000000000002"),
    ("DEFAULT_SESSION_ID", "default"),
]


@pytest.mark.parametrize("field,expected", DEFAULTS)
def test_defaults_match_spec(make_settings, field, expected):
    settings = make_settings()
    actual = getattr(settings, field)
    assert actual == expected, f"{field}: {actual!r} != {expected!r}"


def test_query_instruction_matches_a5(make_settings):
    """Instruction-префикс запроса — дословно из A.5."""
    settings = make_settings()
    assert settings.EMBEDDING_QUERY_INSTRUCTION == (
        "Given a web search query, retrieve relevant passages that answer the query"
    )


def test_semantic_model_name_kept_for_backcompat(make_settings):
    """SEMANTIC_MODEL_NAME ещё жив (удаляется в I5)."""
    assert make_settings().SEMANTIC_MODEL_NAME == "deepvk/USER-bge-m3"


def test_positive_values_are_int_or_float(make_settings):
    """Поля числового типа — примитивы, не строки из ENV."""
    settings = make_settings()
    assert isinstance(settings.EMBEDDING_DIM, int)
    assert isinstance(settings.RRF_K, int)
    assert isinstance(settings.QDRANT_TIMEOUT_S, float)
    assert isinstance(settings.QDRANT_SPARSE_IDF, bool)


def test_env_override_is_applied(monkeypatch, make_settings):
    """ENV переопределяет дефолты (case_sensitive=True)."""
    for key in A6_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("QDRANT_MODE", "local")
    monkeypatch.setenv("QDRANT_COLLECTION", "rag_test")
    settings = Settings(_env_file=None)
    assert settings.QDRANT_MODE == "local"
    assert settings.QDRANT_COLLECTION == "rag_test"


def test_vector_store_defaults_to_memory_offline(monkeypatch):
    """Без ENV приложение работает на in-memory: Qdrant не требуется (I4 AC-6).

    Дефолт ``qdrant`` ломал офлайн-контур: composition root вызывает
    ``ensure_collection()`` на первом запросе, и каждый ``/api/*``/UI-вход
    получал бы ``VectorStoreUnavailableError`` без запущенного сервера.
    """
    monkeypatch.delenv("VECTOR_STORE", raising=False)
    settings = Settings(_env_file=None)

    assert settings.VECTOR_STORE == "memory"


def test_vector_store_qdrant_is_explicit_opt_in(make_settings):
    """Реальный стенд включается явно — ``VECTOR_STORE=qdrant`` (или ENV)."""
    assert make_settings(VECTOR_STORE="qdrant").VECTOR_STORE == "qdrant"


# --------------------------------------------------------------------------- #
# Валидация
# --------------------------------------------------------------------------- #

NON_POSITIVE_CASES = [
    ("EMBEDDING_DIM", 0),
    ("EMBEDDING_DIM", -1),
    ("EMBEDDING_BATCH_SIZE", 0),
    ("EMBEDDING_MAX_TOKENS", 0),
    ("SPARSE_BATCH_SIZE", 0),
    ("SPARSE_MAX_TOKENS", -1),
    ("SPARSE_TOP_TERMS", 0),
    ("RERANKER_MAX_TOKENS", 0),
    ("RERANK_CANDIDATES", -3),
    ("SEARCH_PREFETCH_LIMIT", 0),
    ("SEARCH_TOP_K", 0),
    ("RRF_K", 0),
    ("QDRANT_TIMEOUT_S", 0),
]

ENUM_CASES = [
    ("EMBEDDING_DEVICE", "tpu"),
    ("EMBEDDING_DEVICE", ""),
    ("EMBEDDING_DTYPE", "bf16"),
    ("EMBEDDING_DTYPE", "AUTO"),
    ("SPARSE_PROVIDER", "splade-v3"),
    ("SPARSE_PROVIDER", "Neural_Sparse"),
    ("QDRANT_MODE", "cloud"),
    ("QDRANT_MODE", "Server"),
    ("VECTOR_STORE", "redis"),
    ("VECTOR_STORE", "QDRANT"),
]


@pytest.mark.parametrize("field,value", NON_POSITIVE_CASES)
def test_non_positive_value_rejected(make_settings, field, value):
    with pytest.raises(ValidationError):
        make_settings(**{field: value})


@pytest.mark.parametrize("field,value", ENUM_CASES)
def test_invalid_enum_rejected(make_settings, field, value):
    with pytest.raises(ValidationError):
        make_settings(**{field: value})


@pytest.mark.parametrize(
    "field,value",
    [
        ("EMBEDDING_DIM", "not-a-number"),
        ("RRF_K", "sixty"),
    ],
)
def test_non_numeric_value_rejected(make_settings, field, value):
    with pytest.raises(ValidationError):
        make_settings(**{field: value})


@pytest.mark.parametrize(
    "field,value",
    [
        ("EMBEDDING_DEVICE", "cpu"),
        ("EMBEDDING_DEVICE", "cuda"),
        ("EMBEDDING_DTYPE", "float16"),
        ("QDRANT_MODE", "local"),
        ("VECTOR_STORE", "memory"),
        ("SPARSE_PROVIDER", "lexical"),
        ("SPARSE_PROVIDER", "stub"),
    ],
)
def test_valid_enum_accepted(make_settings, field, value):
    assert getattr(make_settings(**{field: value}), field) == value


def test_sparse_batch_size_upper_bound(make_settings):
    """I2-T2: потолок ``SPARSE_BATCH_SIZE`` = 32 (logits по ~106k словарю)."""
    assert make_settings(SPARSE_BATCH_SIZE=32).SPARSE_BATCH_SIZE == 32
    with pytest.raises(ValidationError):
        make_settings(SPARSE_BATCH_SIZE=33)


# --------------------------------------------------------------------------- #
# M-01: revision-пины HF-загрузок
# --------------------------------------------------------------------------- #

REVISION_FIELDS = ("EMBEDDING_REVISION", "SPARSE_REVISION", "RERANKER_REVISION")


@pytest.mark.parametrize("field", REVISION_FIELDS)
@pytest.mark.parametrize(
    "value",
    [
        "main",
        "v1.0.0",
        "0123456789abcdef0123456789abcdef01234567",
        "refs/pr/1",
        "release/2026_11",
    ],
)
def test_valid_revision_accepted(make_settings, field, value):
    assert getattr(make_settings(**{field: value}), field) == value


@pytest.mark.parametrize("field", REVISION_FIELDS)
@pytest.mark.parametrize(
    "value",
    [
        "main branch",  # пробел внутри
        "ma;in",  # разделитель команд/инъекция
        "..",  # path traversal
        "../main",
        "a..b",
        "rev\t1",
        "x" * 201,  # длиннее 200
    ],
)
def test_invalid_revision_rejected(make_settings, field, value):
    with pytest.raises(ValidationError):
        make_settings(**{field: value})


@pytest.mark.parametrize("field", REVISION_FIELDS)
def test_revision_is_stripped(make_settings, field):
    assert getattr(make_settings(**{field: "  sha-42  "}), field) == "sha-42"


def test_revision_reads_from_env(monkeypatch, make_settings):
    make_settings()
    monkeypatch.setenv("EMBEDDING_REVISION", "  abc123  ")
    assert Settings(_env_file=None).EMBEDDING_REVISION == "abc123"


# --------------------------------------------------------------------------- #
# Секреты
# --------------------------------------------------------------------------- #


def test_secrets_are_secret_str_and_empty_by_default(make_settings):
    settings = make_settings()
    assert isinstance(settings.QDRANT_API_KEY, SecretStr)
    assert isinstance(settings.HF_TOKEN, SecretStr)
    assert settings.QDRANT_API_KEY.get_secret_value() == ""
    assert settings.HF_TOKEN.get_secret_value() == ""


def test_secrets_absent_from_repr_and_dump(make_settings):
    qdrant_key = "qdrant-SUPER-SECRET-key"
    hf_token = "hf_SUPERSECRETTOKEN"
    settings = make_settings(QDRANT_API_KEY=qdrant_key, HF_TOKEN=hf_token)

    assert settings.QDRANT_API_KEY.get_secret_value() == qdrant_key
    assert settings.HF_TOKEN.get_secret_value() == hf_token

    artifacts = [
        repr(settings),
        str(settings),
        str(settings.model_dump()),
        str(settings.model_dump_json()),
        " ".join(f"{k}={v!r}" for k, v in settings.model_dump().items()),
    ]
    for text in artifacts:
        assert qdrant_key not in text
        assert hf_token not in text


def test_secret_reads_from_env(monkeypatch, make_settings):
    for key in A6_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("QDRANT_API_KEY", "env-secret-value")
    settings = Settings(_env_file=None)
    assert settings.QDRANT_API_KEY.get_secret_value() == "env-secret-value"
    assert "env-secret-value" not in repr(settings)


# --------------------------------------------------------------------------- #
# Тяжёлые зависимости не импортируются
# --------------------------------------------------------------------------- #

HEAVY_MODULES = ("torch", "transformers", "qdrant_client")


def test_config_import_does_not_load_heavy_modules():
    code = (
        "import sys, rag_parser.core.config as c; "
        "print(','.join(m for m in %r if m in sys.modules))" % (HEAVY_MODULES,)
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    loaded = [m for m in result.stdout.strip().split(",") if m]
    assert loaded == [], f"config import pulled: {loaded}"
