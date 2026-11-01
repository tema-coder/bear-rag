"""Тесты ``QdrantVectorStore``, которых нет в общем контракте (I3-T2).

Покрывают требования постановки ``coder-I3-T2``:

1. схема коллекции: named ``dense``/``sparse``, ``Cosine``, ``modifier=IDF``,
   payload-индексы из ``PAYLOAD_INDEXES``;
2. R-3: ровно три обязательных ``must`` по keyword-полям плюс опциональные;
3. R-1: ``check_filters`` первым — ошибка до любого RPC (spy-клиент);
4. R-2: ``nan``/``inf`` в dense/sparse запросе — ошибка до RPC;
5. ошибки транспорта → ``VectorStoreUnavailableError`` без URL/пароля;
6. пустой sparse-запрос → работает dense-ветка;
7. ``upsert`` дубликатов id → счётчик = число уникальных;
8. фабрика: ``VECTOR_STORE=qdrant``/``QDRANT_MODE=local``, неизвестные
   значения → ``ConfigurationError``, ``memory`` не изменился;
9. ``api/composition.get_services()`` с ``VECTOR_STORE=qdrant`` (local):
   ``ensure_collection`` ровно один раз, индекс → поиск → stats → delete.

Всё offline: local mode Qdrant, без Docker/сети/весов. Настоящий сервер
проверяется отдельно в ``tests/integration/test_qdrant_server.py`` (skip).
"""

from __future__ import annotations

import subprocess
import sys
import traceback
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip(
    "qdrant_client",
    reason="qdrant-client is not installed (embeddings extra)",
)

from pydantic import SecretStr  # noqa: E402
from qdrant_client import QdrantClient, models  # noqa: E402
from qdrant_client.http.exceptions import (  # noqa: E402
    ResponseHandlingException,
    UnexpectedResponse,
)

from rag_parser.api import composition  # noqa: E402
from rag_parser.application.dto import SearchResult  # noqa: E402
from rag_parser.core.config import settings as global_settings  # noqa: E402
from rag_parser.core.entities import Chunk  # noqa: E402
from rag_parser.core.errors import (  # noqa: E402
    ConfigurationError,
    VectorStoreUnavailableError,
)
from rag_parser.core.ports import (  # noqa: E402
    RetrievalFilters,
    SparseVector,
    VectorPoint,
)
from rag_parser.infrastructure.embeddings.qwen3.stub import (  # noqa: E402
    StubEmbeddingProvider,
)
from rag_parser.infrastructure.sparse.stub import StubSparseEncoder  # noqa: E402
from rag_parser.infrastructure.vector_store import InMemoryVectorStore  # noqa: E402
from rag_parser.infrastructure.vector_store import factory as store_factory  # noqa: E402
from rag_parser.infrastructure.vector_store import qdrant as qdrant_module  # noqa: E402
from rag_parser.infrastructure.vector_store.qdrant import (  # noqa: E402
    QdrantVectorStore,
    UPSERT_BATCH_SIZE,
    _to_filter,
    create_client,
)
from rag_parser.infrastructure.vector_store.schema import PAYLOAD_INDEXES  # noqa: E402
from rag_parser.infrastructure.vector_store.schema import (  # noqa: E402
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DIMENSION = 8
SESSION_ID = "session-1"
TENANT_ID = "tenant-1"
SPACE_ID = "space-1"


# --------------------------------------------------------------------------- #
# Хелперы
# --------------------------------------------------------------------------- #
def _settings(**overrides) -> SimpleNamespace:
    """Stub-настройки (без pydantic): только поля, которые читает хранилище."""
    values = {
        "EMBEDDING_DIM": DIMENSION,
        "QDRANT_COLLECTION": f"specific_{uuid.uuid4().hex}",
        "QDRANT_SPARSE_IDF": False,
        "QDRANT_MODE": "local",
        "QDRANT_LOCAL_PATH": "",
        "QDRANT_URL": "http://localhost:6333",
        "QDRANT_API_KEY": SecretStr(""),
        "QDRANT_TIMEOUT_S": 10.0,
        "RRF_K": 60,
        "SEARCH_PREFETCH_LIMIT": 50,
        "DEFAULT_TENANT_ID": TENANT_ID,
        "DEFAULT_SPACE_ID": SPACE_ID,
        "DEFAULT_SESSION_ID": "default",
        "SPARSE_TOP_TERMS": 256,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _store(settings=None, **kwargs) -> QdrantVectorStore:
    """Хранилище на чистом in-memory клиенте (local mode)."""
    return QdrantVectorStore(
        settings if settings is not None else _settings(),
        client=QdrantClient(path=":memory:"),
        **kwargs,
    )


def _filters(**overrides) -> RetrievalFilters:
    return RetrievalFilters.scoped(
        overrides.pop("session_id", SESSION_ID),
        overrides.pop("tenant_id", TENANT_ID),
        overrides.pop("space_id", SPACE_ID),
        **overrides,
    )


def _vector(head=None, dimension: int = DIMENSION) -> tuple[float, ...]:
    values = [float(value) for value in (head or [])]
    return tuple(values + [0.0] * (dimension - len(values)))


def _sparse(**weights: float) -> SparseVector:
    items = sorted(weights.items())
    return SparseVector(
        indices=tuple(ord(name[0]) for name, _ in items),
        values=tuple(value for _, value in items),
    )


def _point(
    *,
    dense: tuple[float, ...] | None = None,
    sparse: SparseVector | None = None,
    payload: dict | None = None,
    sequence: int = 0,
    point_id=None,
) -> VectorPoint:
    body = {
        "chunk_id": str(point_id or uuid.uuid4()),
        "document_id": "doc-a",
        "document_version": 1,
        "sequence": sequence,
        "session_id": SESSION_ID,
        "tenant_id": TENANT_ID,
        "space_id": SPACE_ID,
        "block_type": "text",
        "text": "текст",
    }
    if payload:
        body.update(payload)
    return VectorPoint(
        id=point_id or uuid.uuid4(),
        dense=dense if dense is not None else _vector([1.0]),
        sparse=sparse if sparse is not None else _sparse(a=1.0),
        payload=body,
    )


class _NoRpcClient:
    """Клиент-шпион: любое обращение к API — провал теста (R-1/R-2).

    Проверяет «ошибка **до** RPC»: если реализация валидирует вход после
    обращения к хранилищу, это видно по списку ``calls`` и AssertionError.
    """

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __getattr__(self, name: str):
        def _fail(*_args, **_kwargs):
            self.calls.append(name)
            raise AssertionError(f"RPC must not be called: {name}")

        return _fail


class _RecordingClient:
    """Прокси над реальным клиентом: запоминает вызовы ``create_payload_index``.

    В local mode payload-индексы — no-op (RESEARCH 02 §A.6) и в
    ``get_collection().payload_schema`` не видны, поэтому факт и схема вызова
    проверяются на прокси.
    """

    def __init__(self, inner: QdrantClient) -> None:
        self._inner = inner
        self.payload_index_calls: list[tuple[str, object]] = []

    def create_payload_index(self, collection_name, *, field_name=None, field_schema=None, **kwargs):
        self.payload_index_calls.append((field_name, field_schema))
        return self._inner.create_payload_index(
            collection_name,
            field_name=field_name,
            field_schema=field_schema,
            **kwargs,
        )

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


class _FailingClient:
    """Клиент, падающий заданным исключением на любом обращении."""

    def __init__(self, error: BaseException) -> None:
        self._error = error

    def __getattr__(self, name: str):
        def _raise(*_args, **_kwargs):
            raise self._error

        return _raise


class _FailingMethodClient:
    """Падает только на одном методе; остальное делегирует реальному клиенту.

    Нужен, чтобы проверить транспортную ветку конкретной операции
    (``query_points``/``count``/``delete``/``upsert``), а не общий отказ
    ``collection_exists``.
    """

    def __init__(self, inner, method: str, error: BaseException) -> None:
        self._inner = inner
        self._method = method
        self._error = error

    def __getattr__(self, name: str):
        if name == self._method:
            def _raise(*_args, **_kwargs):
                raise self._error

            return _raise
        return getattr(self._inner, name)


class _RecordingUpsertClient:
    """Прокси над реальным клиентом: запоминает пачки ``upsert`` (AC-8)."""

    def __init__(self, inner: QdrantClient) -> None:
        self._inner = inner
        self.upsert_batches: list[list] = []

    def upsert(self, collection_name, *, points=None, **kwargs):
        batch = list(points or [])
        self.upsert_batches.append(batch)
        return self._inner.upsert(collection_name, points=batch, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


class _FailingUpsertCallClient:
    """Прокси, падающий на N-м вызове ``upsert`` (частичная запись)."""

    def __init__(self, inner: QdrantClient, fail_on_call: int, error: BaseException) -> None:
        self._inner = inner
        self._fail_on = fail_on_call
        self._error = error
        self.calls = 0

    def upsert(self, collection_name, *, points=None, **kwargs):
        self.calls += 1
        if self.calls == self._fail_on:
            raise self._error
        return self._inner.upsert(collection_name, points=list(points or []), **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


# --------------------------------------------------------------------------- #
# 1. Схема коллекции
# --------------------------------------------------------------------------- #
class TestCollectionSchema:
    """Имена векторов, метрика, IDF и payload-индексы (A.1/A.2)."""

    @pytest.mark.parametrize("sparse_idf", [False, True])
    def test_named_vectors_and_modifier(self, sparse_idf: bool) -> None:
        store = _store(_settings(QDRANT_SPARSE_IDF=sparse_idf))
        store.ensure_collection()

        info = store._client.get_collection(store._collection)
        params = info.config.params

        assert set(params.vectors) == {DENSE_VECTOR_NAME}
        dense = params.vectors[DENSE_VECTOR_NAME]
        assert dense.size == DIMENSION
        assert dense.distance == models.Distance.COSINE
        assert set(params.sparse_vectors) == {SPARSE_VECTOR_NAME}
        assert params.sparse_vectors[SPARSE_VECTOR_NAME].modifier == (
            models.Modifier.IDF if sparse_idf else None
        )

    def test_payload_indexes_created_for_every_schema_key(self) -> None:
        settings = _settings()
        proxy = _RecordingClient(QdrantClient(path=":memory:"))
        store = QdrantVectorStore(settings, client=proxy)

        store.ensure_collection()

        created = dict(proxy.payload_index_calls)
        assert set(created) == set(PAYLOAD_INDEXES)
        for field, schema_name in PAYLOAD_INDEXES.items():
            expected = (
                models.PayloadSchemaType.KEYWORD
                if schema_name == "keyword"
                else models.PayloadSchemaType.INTEGER
            )
            assert created[field] == expected

    def test_existing_collection_with_wrong_dimension_is_rejected(self) -> None:
        client = QdrantClient(path=":memory:")
        collection = f"wrong_dim_{uuid.uuid4().hex}"
        client.create_collection(
            collection_name=collection,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=DIMENSION + 1, distance=models.Distance.COSINE
                )
            },
            sparse_vectors_config={SPARSE_VECTOR_NAME: models.SparseVectorParams()},
        )
        store = QdrantVectorStore(
            _settings(QDRANT_COLLECTION=collection), client=client
        )

        with pytest.raises(ConfigurationError, match=f"EMBEDDING_DIM={DIMENSION}"):
            store.ensure_collection()

    def test_existing_collection_without_sparse_vector_is_rejected(self) -> None:
        client = QdrantClient(path=":memory:")
        collection = f"no_sparse_{uuid.uuid4().hex}"
        client.create_collection(
            collection_name=collection,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=DIMENSION, distance=models.Distance.COSINE
                )
            },
        )
        store = QdrantVectorStore(
            _settings(QDRANT_COLLECTION=collection), client=client
        )

        with pytest.raises(ConfigurationError, match="sparse vector"):
            store.ensure_collection()

    def test_unnamed_dense_vector_is_rejected(self) -> None:
        """Коллекция без named-вектора не совместима со схемой A.2."""
        client = QdrantClient(path=":memory:")
        collection = f"unnamed_{uuid.uuid4().hex}"
        client.create_collection(
            collection_name=collection,
            vectors_config=models.VectorParams(
                size=DIMENSION, distance=models.Distance.COSINE
            ),
        )
        store = QdrantVectorStore(
            _settings(QDRANT_COLLECTION=collection), client=client
        )

        with pytest.raises(ConfigurationError, match="dense size"):
            store.ensure_collection()

    def test_ensure_collection_is_idempotent_with_indexes(self) -> None:
        proxy = _RecordingClient(QdrantClient(path=":memory:"))
        store = QdrantVectorStore(_settings(), client=proxy)

        store.ensure_collection()
        store.ensure_collection()

        # Второй вызов видит существующую коллекцию и индексы не пересоздаёт.
        assert len(proxy.payload_index_calls) == len(PAYLOAD_INDEXES)


# --------------------------------------------------------------------------- #
# 2. R-3: обязательные и опциональные условия фильтра
# --------------------------------------------------------------------------- #
class TestFilterScope:
    """``_to_filter``: ровно три обязательных ``must`` по скоупу (R-3)."""

    def test_exactly_three_required_match_values(self) -> None:
        built = _to_filter(_filters())

        assert len(built.must) == 3
        by_key = {condition.key: condition.match for condition in built.must}
        assert set(by_key) == {"session_id", "tenant_id", "space_id"}
        for key, expected in (
            ("session_id", SESSION_ID),
            ("tenant_id", TENANT_ID),
            ("space_id", SPACE_ID),
        ):
            assert isinstance(by_key[key], models.MatchValue)
            assert by_key[key].value == expected

    def test_optional_conditions_are_appended(self) -> None:
        built = _to_filter(
            _filters(
                document_id="doc-a",
                document_version=2,
                block_types=("text", "table"),
            )
        )

        assert len(built.must) == 6
        keys = [condition.key for condition in built.must]
        assert keys[:3] == ["session_id", "tenant_id", "space_id"]
        assert keys[3:] == ["document_id", "document_version", "block_type"]
        block_match = built.must[-1].match
        assert isinstance(block_match, models.MatchAny)
        assert block_match.any == ["text", "table"]

    def test_incomplete_scope_is_rejected_by_builder(self) -> None:
        """``_to_filter`` fail-closed и при прямом вызове."""
        with pytest.raises(ConfigurationError, match="tenant_id"):
            _to_filter(RetrievalFilters(session_id=SESSION_ID))


# --------------------------------------------------------------------------- #
# 3-4. R-1/R-2: ошибки до любого RPC
# --------------------------------------------------------------------------- #
class TestValidationHappensBeforeRpc:
    """Неполный скоуп и нефинитный запрос отвергаются без обращений к Qdrant."""

    @pytest.mark.parametrize("method", ["search", "search_hybrid", "delete", "stats"])
    def test_check_filters_is_first(self, method: str) -> None:
        client = _NoRpcClient()
        store = QdrantVectorStore(_settings(), client=client)
        broken = RetrievalFilters(session_id=SESSION_ID)

        calls = {
            "search": lambda: store.search(_vector([1.0]), broken, top_k=5),
            "search_hybrid": lambda: store.search_hybrid(
                _vector([1.0]), _sparse(a=1.0), broken, top_k=5
            ),
            "delete": lambda: store.delete(broken),
            "stats": lambda: store.stats(broken),
        }

        with pytest.raises(ConfigurationError, match="tenant_id"):
            calls[method]()
        assert client.calls == []

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    def test_non_finite_dense_query_is_rejected(self, bad: float) -> None:
        client = _NoRpcClient()
        store = QdrantVectorStore(_settings(), client=client)
        query = _vector([bad])

        with pytest.raises(ConfigurationError, match="non-finite"):
            store.search(query, _filters(), top_k=5)
        with pytest.raises(ConfigurationError, match="non-finite"):
            store.search_hybrid(query, _sparse(a=1.0), _filters(), top_k=5)
        assert client.calls == []

    def test_non_finite_sparse_query_is_rejected(self) -> None:
        client = _NoRpcClient()
        store = QdrantVectorStore(_settings(), client=client)
        broken = SparseVector(indices=(97,), values=(float("nan"),))

        with pytest.raises(ConfigurationError, match="non-finite"):
            store.search_hybrid(_vector([1.0]), broken, _filters(), top_k=5)
        assert client.calls == []

    def test_malformed_sparse_query_is_rejected(self) -> None:
        client = _NoRpcClient()
        store = QdrantVectorStore(_settings(), client=client)
        broken = SparseVector(indices=(97, 98), values=(1.0,))

        with pytest.raises(ConfigurationError, match="malformed"):
            store.search_hybrid(_vector([1.0]), broken, _filters(), top_k=5)
        assert client.calls == []

    def test_wrong_query_dimension_is_rejected(self) -> None:
        client = _NoRpcClient()
        store = QdrantVectorStore(_settings(), client=client)

        with pytest.raises(ConfigurationError, match="dimension mismatch"):
            store.search((1.0, 2.0), _filters(), top_k=5)
        assert client.calls == []


# --------------------------------------------------------------------------- #
# 5. Ошибки транспорта: безопасный текст
# --------------------------------------------------------------------------- #
class TestTransportErrors:
    """Исключения Qdrant не утекают наружу как есть (REQ-17/REQ-19)."""

    @pytest.mark.parametrize(
        ("operation", "method", "label"),
        [
            ("search", "query_points", "search"),
            ("search_hybrid", "query_points", "search_hybrid"),
            ("delete", "delete", "delete"),
            ("stats", "count", "count"),
            ("upsert", "upsert", "upsert"),
        ],
    )
    def test_connect_error_becomes_unavailable(
        self, operation: str, method: str, label: str
    ) -> None:
        store = _store()
        store.ensure_collection()
        store._client = _FailingMethodClient(
            store._client,
            method,
            ResponseHandlingException("http://user:pass@host:6333"),
        )
        calls = {
            "search": lambda: store.search(_vector([1.0]), _filters(), top_k=5),
            "search_hybrid": lambda: store.search_hybrid(
                _vector([1.0]), _sparse(a=1.0), _filters(), top_k=5
            ),
            "delete": lambda: store.delete(_filters()),
            "stats": lambda: store.stats(_filters()),
            "upsert": lambda: store.upsert([_point()]),
        }

        with pytest.raises(VectorStoreUnavailableError) as excinfo:
            calls[operation]()

        message = str(excinfo.value)
        for secret in ("http", "user", "pass", "host", "6333"):
            assert secret not in message
        assert f"{label} failed" in message
        # Исходное исключение не прицеплено: трейс не печатает URL.
        assert excinfo.value.__cause__ is None
        assert excinfo.value.__context__ is None

    def test_collection_exists_failure_is_sanitized(self) -> None:
        error = ResponseHandlingException("http://user:pass@host:6333")
        store = QdrantVectorStore(_settings(), client=_FailingClient(error))

        with pytest.raises(VectorStoreUnavailableError) as excinfo:
            store.search(_vector([1.0]), _filters(), top_k=5)
        assert "collection_exists" in str(excinfo.value)
        assert "user" not in str(excinfo.value)
        assert excinfo.value.__context__ is None

    def test_unexpected_response_becomes_unavailable(self) -> None:
        error = UnexpectedResponse(
            status_code=500,
            reason_phrase="Internal Server Error",
            content=b"http://user:pass@host",
            headers={},
        )
        store = QdrantVectorStore(_settings(), client=_FailingClient(error))

        with pytest.raises(VectorStoreUnavailableError) as excinfo:
            store.ensure_collection()
        assert "http" not in str(excinfo.value)
        assert "user" not in str(excinfo.value)

    def test_os_error_becomes_unavailable(self) -> None:
        store = QdrantVectorStore(
            _settings(), client=_FailingClient(OSError("disk http://user:pass@host"))
        )

        with pytest.raises(VectorStoreUnavailableError) as excinfo:
            store.stats(_filters())
        assert "user" not in str(excinfo.value)


class TestTransportContextIsCleared:
    """D-02: секрет не остаётся даже в ``__context__`` (security hygiene).

    ``raise X from None`` внутри ``except`` очищает только ``__cause__`` и
    выставляет ``__suppress_context__``, а ``__context__`` продолжает хранить
    ``ResponseHandlingException`` с URL и ``api_key``. Здесь поднятие
    происходит вне обработчика (``_call``), поэтому цепочка пуста целиком.
    """

    SECRET = "http://user:pass@host:6333 api_key=s3cr3t"

    def _assert_clean(self, error: VectorStoreUnavailableError) -> None:
        assert error.__cause__ is None
        assert error.__context__ is None
        # Подавлять нечего: контекста нет вовсе, а не «скрыт флагом».
        assert error.__suppress_context__ is False
        assert "s3cr3t" not in repr(error)
        assert "s3cr3t" not in str(error)

    def test_collection_exists_failure_clears_context(self) -> None:
        store = QdrantVectorStore(
            _settings(),
            client=_FailingClient(ResponseHandlingException(self.SECRET)),
        )

        with pytest.raises(VectorStoreUnavailableError) as excinfo:
            store.search(_vector([1.0]), _filters(), top_k=5)

        self._assert_clean(excinfo.value)

    def test_query_failure_clears_context(self) -> None:
        store = _store()
        store.ensure_collection()
        store._client = _FailingMethodClient(
            store._client, "query_points", ResponseHandlingException(self.SECRET)
        )

        with pytest.raises(VectorStoreUnavailableError) as excinfo:
            store.search_hybrid(
                _vector([1.0]), _sparse(a=1.0), _filters(), top_k=5
            )

        self._assert_clean(excinfo.value)

    def test_ensure_collection_failure_clears_context(self) -> None:
        store = QdrantVectorStore(
            _settings(),
            client=_FailingClient(ResponseHandlingException(self.SECRET)),
        )

        with pytest.raises(VectorStoreUnavailableError) as excinfo:
            store.ensure_collection()

        self._assert_clean(excinfo.value)


class TestMissingCollection:
    """Не созданная коллекция — недоступное хранилище, а не падение."""

    @pytest.mark.parametrize("operation", ["upsert", "search", "hybrid", "delete", "stats"])
    def test_missing_collection_is_diagnosed(self, operation: str) -> None:
        store = _store()
        calls = {
            "upsert": lambda: store.upsert([_point()]),
            "search": lambda: store.search(_vector([1.0]), _filters(), top_k=5),
            "hybrid": lambda: store.search_hybrid(
                _vector([1.0]), _sparse(a=1.0), _filters(), top_k=5
            ),
            "delete": lambda: store.delete(_filters()),
            "stats": lambda: store.stats(_filters()),
        }

        with pytest.raises(VectorStoreUnavailableError, match="collection is not created"):
            calls[operation]()


# --------------------------------------------------------------------------- #
# 6. Пустая sparse-ветка
# --------------------------------------------------------------------------- #
class TestSparseBranch:
    """Пустой sparse-запрос не ломает гибридный поиск."""

    def test_empty_sparse_uses_dense_branch_only(self) -> None:
        store = _store()
        store.ensure_collection()
        point = _point(dense=_vector([1.0]), sparse=_sparse(a=1.0))
        store.upsert([point])

        hits = store.search_hybrid(
            _vector([1.0]),
            SparseVector(indices=(), values=()),
            _filters(),
            top_k=5,
        )

        assert [hit.chunk_id for hit in hits] == [point.payload["chunk_id"]]
        assert hits[0].dense_score is not None
        # Sparse-вклад отсутствует: компонентный скор ветки — 0.0.
        assert hits[0].sparse_score == 0.0
        assert hits[0].rrf_score == pytest.approx(hits[0].score)


# --------------------------------------------------------------------------- #
# 7. upsert: дубликаты, строгая валидация, иммутабельность
# --------------------------------------------------------------------------- #
class TestUpsert:
    """Счётчик уникальных id, отказ на нефинитных векторах, копия payload."""

    def test_duplicate_ids_count_once_and_last_wins(self) -> None:
        store = _store()
        store.ensure_collection()
        point_id = uuid.uuid4()
        first = _point(point_id=point_id, payload={"text": "первый"})
        second = _point(
            point_id=point_id,
            dense=_vector([0.5, 0.5]),
            payload={"text": "второй"},
        )

        assert store.upsert([first, second]) == 1
        assert store.stats(_filters()).points == 1
        hits = store.search(_vector([0.5, 0.5]), _filters(), top_k=10)
        assert hits[0].payload["text"] == "второй"

    def test_empty_batch_writes_nothing(self) -> None:
        store = _store()
        store.ensure_collection()

        assert store.upsert([]) == 0
        assert store.stats(_filters()).points == 0

    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    def test_non_finite_dense_point_is_rejected(self, bad: float) -> None:
        store = _store()
        store.ensure_collection()

        with pytest.raises(ConfigurationError, match="non-finite"):
            store.upsert([_point(dense=_vector([bad]))])
        assert store.stats(_filters()).points == 0

    def test_non_finite_sparse_point_is_rejected(self) -> None:
        store = _store()
        store.ensure_collection()

        with pytest.raises(ConfigurationError, match="non-finite"):
            store.upsert(
                [_point(sparse=SparseVector(indices=(97,), values=(float("inf"),)))]
            )
        assert store.stats(_filters()).points == 0

    def test_malformed_sparse_point_is_rejected(self) -> None:
        store = _store()
        store.ensure_collection()

        with pytest.raises(ConfigurationError, match="malformed"):
            store.upsert(
                [_point(sparse=SparseVector(indices=(97, 98), values=(1.0,)))]
            )
        assert store.stats(_filters()).points == 0

    def test_wrong_point_dimension_is_rejected(self) -> None:
        store = _store()
        store.ensure_collection()

        with pytest.raises(ConfigurationError, match="dimension mismatch"):
            store.upsert([_point(dense=(1.0, 0.0))])
        assert store.stats(_filters()).points == 0

    def test_input_payload_and_sequence_are_not_mutated(self) -> None:
        store = _store()
        store.ensure_collection()
        point = _point(payload={"nested": {"tags": ["a"]}})
        points = [point]
        snapshot = point.payload["chunk_id"]

        store.upsert(points)
        point.payload["text"] = "мутация"
        point.payload["nested"]["tags"].append("b")

        assert points == [point]
        hits = store.search(_vector([1.0]), _filters(), top_k=10)
        assert hits[0].payload["text"] == "текст"
        assert hits[0].payload["nested"]["tags"] == ["a"]
        assert hits[0].payload["chunk_id"] == snapshot


# --------------------------------------------------------------------------- #
# 7b. Батчирование upsert (AC-8: серверный лимит запроса ~32 МБ)
# --------------------------------------------------------------------------- #
class TestUpsertBatching:
    """Точки уходят пачками ``UPSERT_BATCH_SIZE``, счётчик — по уникальным id."""

    def test_large_batch_is_split_into_rpc_calls(self) -> None:
        client = _RecordingUpsertClient(QdrantClient(path=":memory:"))
        store = QdrantVectorStore(_settings(), client=client)
        store.ensure_collection()
        points = [_point(sequence=index) for index in range(200)]

        indexed = store.upsert(points)

        assert indexed == 200
        expected_calls = -(-200 // UPSERT_BATCH_SIZE)
        assert expected_calls >= 4
        assert len(client.upsert_batches) == expected_calls
        # Ни одна пачка не превышает лимит, ни одна точка не потеряна.
        assert all(len(batch) <= UPSERT_BATCH_SIZE for batch in client.upsert_batches)
        assert sum(len(batch) for batch in client.upsert_batches) == 200
        assert store.stats(_filters()).points == 200
        assert len(store.search(_vector([1.0]), _filters(), top_k=200)) == 200

    def test_duplicates_inside_and_between_batches_count_once(self) -> None:
        client = _RecordingUpsertClient(QdrantClient(path=":memory:"))
        store = QdrantVectorStore(_settings(), client=client)
        store.ensure_collection()
        unique_ids = [uuid.uuid4() for _ in range(150)]
        first = [
            _point(point_id=point_id, sequence=index, payload={"text": "старый"})
            for index, point_id in enumerate(unique_ids)
        ]
        # Повтор первых 40 id: дедупликация идёт до батчинга, поэтому эти
        # дубликаты «пересекают» границу первой пачки, но не создают записей.
        repeats = [
            _point(point_id=point_id, sequence=index, payload={"text": "новый"})
            for index, point_id in enumerate(unique_ids[:40])
        ]

        indexed = store.upsert(first + repeats)

        assert indexed == 150
        assert len(client.upsert_batches) == -(-150 // UPSERT_BATCH_SIZE)
        assert sum(len(batch) for batch in client.upsert_batches) == 150
        assert store.stats(_filters()).points == 150
        hits = store.search(_vector([1.0]), _filters(), top_k=200)
        assert len(hits) == 150
        # Последнее вхождение побеждает (REQ-8: повторный upsert перезаписывает).
        repeated_ids = {str(point_id) for point_id in unique_ids[:40]}
        texts = {
            hit.payload["chunk_id"]: hit.payload["text"]
            for hit in hits
            if hit.payload["chunk_id"] in repeated_ids
        }
        assert texts and set(texts.values()) == {"новый"}

    def test_failure_on_second_batch_is_sanitized_and_partial(self) -> None:
        inner = QdrantClient(path=":memory:")
        client = _FailingUpsertCallClient(
            inner,
            fail_on_call=2,
            error=ResponseHandlingException("http://user:pass@host:6333"),
        )
        store = QdrantVectorStore(_settings(), client=client)
        store.ensure_collection()
        points = [_point(sequence=index) for index in range(130)]

        with pytest.raises(VectorStoreUnavailableError) as excinfo:
            store.upsert(points)

        message = str(excinfo.value)
        for secret in ("http", "user", "pass", "host", "6333", "api_key"):
            assert secret not in message
        assert "upsert failed" in message
        assert excinfo.value.__cause__ is None
        assert excinfo.value.__context__ is None
        # Частичная запись документирована: первая пачка закоммичена, вторая нет.
        assert client.calls == 2
        assert store.stats(_filters()).points == UPSERT_BATCH_SIZE

        # Идемпотентность (REQ-8): повторный upsert досылает остаток.
        store._client = inner
        assert store.upsert(points) == 130
        assert store.stats(_filters()).points == 130

    def test_exact_batch_boundary_uses_single_call(self) -> None:
        client = _RecordingUpsertClient(QdrantClient(path=":memory:"))
        store = QdrantVectorStore(_settings(), client=client)
        store.ensure_collection()
        points = [_point(sequence=index) for index in range(UPSERT_BATCH_SIZE)]

        assert store.upsert(points) == UPSERT_BATCH_SIZE
        assert len(client.upsert_batches) == 1

    def test_one_extra_point_adds_second_call(self) -> None:
        client = _RecordingUpsertClient(QdrantClient(path=":memory:"))
        store = QdrantVectorStore(_settings(), client=client)
        store.ensure_collection()
        points = [_point(sequence=index) for index in range(UPSERT_BATCH_SIZE + 1)]

        assert store.upsert(points) == UPSERT_BATCH_SIZE + 1
        assert [len(batch) for batch in client.upsert_batches] == [
            UPSERT_BATCH_SIZE,
            1,
        ]

    def test_batch_size_is_bounded_by_request_limit(self) -> None:
        """64 × 33 КБ ≈ 2 МБ — запас до серверного лимита ~32 МБ (AC-8)."""
        assert UPSERT_BATCH_SIZE == 64
        assert UPSERT_BATCH_SIZE * 33 * 1024 < 32 * 1024 * 1024


# --------------------------------------------------------------------------- #
# 8. Фабрика и create_client
# --------------------------------------------------------------------------- #
class TestFactory:
    """``build_vector_store``: qdrant/memory и отказ без fallback (REQ-10)."""

    def test_qdrant_local_returns_store(self) -> None:
        store = store_factory.build_vector_store(_settings(VECTOR_STORE="qdrant"))

        assert isinstance(store, QdrantVectorStore)
        assert store.dimension == DIMENSION

    def test_memory_is_unchanged(self) -> None:
        store = store_factory.build_vector_store(_settings(VECTOR_STORE="memory"))

        assert isinstance(store, InMemoryVectorStore)

    @pytest.mark.parametrize("value", ["redis", "", "QDRANT", "Memory"])
    def test_unknown_vector_store_is_rejected(self, value: str) -> None:
        with pytest.raises(ConfigurationError, match="unknown VECTOR_STORE"):
            store_factory.build_vector_store(_settings(VECTOR_STORE=value))

    def test_unknown_qdrant_mode_is_rejected(self) -> None:
        with pytest.raises(ConfigurationError, match="unknown QDRANT_MODE"):
            store_factory.build_vector_store(
                _settings(VECTOR_STORE="qdrant", QDRANT_MODE="cloud")
            )

    def test_local_path_is_forwarded(self, tmp_path) -> None:
        path = tmp_path / "qdrant_local"
        store = store_factory.build_vector_store(
            _settings(VECTOR_STORE="qdrant", QDRANT_LOCAL_PATH=str(path))
        )
        store.ensure_collection()

        assert path.exists()

    def test_server_client_kwargs(self, monkeypatch) -> None:
        captured: dict = {}

        class _FakeClient:
            def __init__(self, **kwargs) -> None:
                captured.update(kwargs)

        monkeypatch.setattr(qdrant_module, "QdrantClient", _FakeClient)
        client = create_client(
            _settings(
                QDRANT_MODE="server",
                QDRANT_URL="http://qdrant.internal:6333",
                QDRANT_API_KEY=SecretStr("s3cr3t"),
                QDRANT_TIMEOUT_S=3.5,
            )
        )

        assert isinstance(client, _FakeClient)
        assert captured["url"] == "http://qdrant.internal:6333"
        assert captured["api_key"] == "s3cr3t"
        assert captured["timeout"] == 3.5
        assert captured["prefer_grpc"] is False

    def test_server_without_api_key(self, monkeypatch) -> None:
        captured: dict = {}

        class _FakeClient:
            def __init__(self, **kwargs) -> None:
                captured.update(kwargs)

        monkeypatch.setattr(qdrant_module, "QdrantClient", _FakeClient)
        create_client(_settings(QDRANT_MODE="server", QDRANT_API_KEY=""))

        assert captured["api_key"] is None

    def test_local_client_uses_memory_path_by_default(self, monkeypatch) -> None:
        captured: dict = {}

        class _FakeClient:
            def __init__(self, **kwargs) -> None:
                captured.update(kwargs)

        monkeypatch.setattr(qdrant_module, "QdrantClient", _FakeClient)
        create_client(_settings(QDRANT_MODE="local", QDRANT_LOCAL_PATH=""))

        assert captured == {"path": ":memory:"}


class TestPackageLaziness:
    """Импорт пакета не тянет ``qdrant_client`` (TECH-9, AC-6)."""

    def test_package_import_does_not_import_qdrant_client(self) -> None:
        code = (
            "import sys\n"
            "import rag_parser.infrastructure.vector_store as store\n"
            "if 'qdrant_client' in sys.modules:\n"
            "    raise SystemExit('qdrant_client imported at package import')\n"
            "if 'QdrantVectorStore' not in dir(store):\n"
            "    raise SystemExit('QdrantVectorStore is not advertised')\n"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr or completed.stdout

    def test_lazy_attribute_and_unknown_name(self) -> None:
        import rag_parser.infrastructure.vector_store as package

        assert package.QdrantVectorStore is QdrantVectorStore
        with pytest.raises(AttributeError, match="no attribute"):
            package.no_such_backend  # noqa: B018 - проверяем протокол __getattr__


# --------------------------------------------------------------------------- #
# 9. Composition root: VECTOR_STORE=qdrant (local), F-2
# --------------------------------------------------------------------------- #
@pytest.fixture(autouse=True)
def _clean_singleton():
    composition.reset_services()
    yield
    composition.reset_services()


@pytest.fixture
def qdrant_services(monkeypatch):
    """Граф сервисов с реальным QdrantVectorStore в local mode (без весов)."""
    collection = f"composition_{uuid.uuid4().hex}"
    for name, value in (
        ("VECTOR_STORE", "qdrant"),
        ("QDRANT_MODE", "local"),
        ("QDRANT_LOCAL_PATH", ""),
        ("QDRANT_COLLECTION", collection),
        ("QDRANT_SPARSE_IDF", False),
        ("EMBEDDING_DIM", DIMENSION),
        ("SPARSE_TOP_TERMS", 256),
        ("SEARCH_TOP_K", 10),
        ("SEARCH_PREFETCH_LIMIT", 10),
        ("RERANK_CANDIDATES", 10),
    ):
        monkeypatch.setattr(global_settings, name, value)

    embedding = StubEmbeddingProvider(global_settings)
    sparse = StubSparseEncoder(global_settings)
    monkeypatch.setattr(composition, "build_embedding_provider", lambda: embedding)
    monkeypatch.setattr(composition, "build_sparse_encoder", lambda _settings: sparse)
    monkeypatch.setattr(composition, "build_reranker", lambda: None)

    ensure_calls: list[int] = []
    real_build = store_factory.build_vector_store

    def build(settings_obj):
        store = real_build(settings_obj)
        original = store.ensure_collection

        def counting_ensure() -> None:
            ensure_calls.append(1)
            original()

        store.ensure_collection = counting_ensure
        return store

    monkeypatch.setattr(composition, "build_vector_store", build)
    return SimpleNamespace(ensure_calls=ensure_calls, collection=collection)


def _chunk(document_id, sequence: int = 0) -> Chunk:
    return Chunk(
        id=uuid.uuid4(),
        document_id=document_id,
        document_version=1,
        sequence=sequence,
        text=f"текст чанка номер {sequence}",
        token_count=4,
        metadata={
            "block_type": "text",
            "parent_id": "h_1",
            "breadcrumb": "Раздел 1",
            "chunk_order": sequence,
        },
    )


class TestCompositionRoot:
    """F-2: ``ensure_collection`` ровно один раз и только в ``get_services``."""

    def test_services_are_wired_with_qdrant_store(self, qdrant_services) -> None:
        services = composition.get_services()

        assert isinstance(services.store, QdrantVectorStore)
        assert services.store._collection == qdrant_services.collection
        # Повторные вызовы не собирают граф и не трогают схему.
        composition.get_services()
        composition.get_services()
        assert qdrant_services.ensure_calls == [1]

    def test_index_search_stats_delete_round_trip(self, qdrant_services) -> None:
        services = composition.get_services()
        document_id = uuid.uuid4()
        filters = RetrievalFilters.scoped(
            "session-1",
            global_settings.DEFAULT_TENANT_ID,
            global_settings.DEFAULT_SPACE_ID,
            document_id=str(document_id),
        )

        result = services.indexer.execute(
            document_id=str(document_id),
            chunks=[_chunk(document_id, 0), _chunk(document_id, 1)],
            session_id="session-1",
            filename="report.docx",
            mime_type=None,
            document_version=1,
        )
        assert result.indexed == 2

        search: SearchResult = services.searcher.search(
            "текст чанка номер 1", filters, top_k=2, use_rerank=False
        )
        assert search.hits
        assert all(hit.payload["document_id"] == str(document_id) for hit in search.hits)

        assert services.store.stats(filters).points == 2
        assert services.store.delete(filters) == 2
        assert services.store.stats(filters).points == 0
        # Граф собран один раз: схема инициализирована ровно в get_services.
        assert qdrant_services.ensure_calls == [1]


# --------------------------------------------------------------------------- #
# Настройки: размерность и QDRANT_LOCAL_PATH
# --------------------------------------------------------------------------- #
class TestSettingsIntegration:
    """``QDRANT_LOCAL_PATH`` читается из Settings; размерность валидируется."""

    def test_qdrant_local_path_default_is_memory(self) -> None:
        from rag_parser.core.config import Settings

        assert Settings(_env_file=None, QDRANT_LOCAL_PATH="").QDRANT_LOCAL_PATH == ""

    def test_dimension_is_fixed_and_checked(self) -> None:
        settings = _settings()
        store = QdrantVectorStore(settings, client=QdrantClient(path=":memory:"))
        store.ensure_collection()
        assert store.dimension == DIMENSION

        settings.EMBEDDING_DIM = DIMENSION + 1
        with pytest.raises(ConfigurationError, match="already initialized"):
            store.stats(_filters())

    @pytest.mark.parametrize("bad", [0, -1, "not-a-number", None])
    def test_invalid_dimension_is_rejected(self, bad) -> None:
        store = QdrantVectorStore(
            _settings(EMBEDDING_DIM=bad), client=QdrantClient(path=":memory:")
        )

        with pytest.raises(ConfigurationError, match="EMBEDDING_DIM"):
            store.ensure_collection()


class TestPayloadFallback:
    """Точка без ``payload["chunk_id"]``: ключ выдачи — id точки (L-04)."""

    def test_missing_chunk_id_falls_back_to_point_id(self) -> None:
        client = QdrantClient(path=":memory:")
        collection = f"fallback_{uuid.uuid4().hex}"
        client.create_collection(
            collection_name=collection,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=DIMENSION, distance=models.Distance.COSINE
                )
            },
            sparse_vectors_config={SPARSE_VECTOR_NAME: models.SparseVectorParams()},
        )
        point_id = str(uuid.uuid4())
        client.upsert(
            collection,
            points=[
                models.PointStruct(
                    id=point_id,
                    vector={DENSE_VECTOR_NAME: _vector([1.0])},
                    payload={
                        "session_id": SESSION_ID,
                        "tenant_id": TENANT_ID,
                        "space_id": SPACE_ID,
                    },
                )
            ],
            wait=True,
        )
        store = QdrantVectorStore(
            _settings(QDRANT_COLLECTION=collection), client=client
        )

        hits = store.search(_vector([1.0]), _filters(), top_k=5)

        assert [hit.chunk_id for hit in hits] == [point_id]


# --------------------------------------------------------------------------- #
# 10. Приёмка I3-T6: негативные и граничные сценарии (пп. 2.4.2–2.4.4,
#     2.4.6, 2.4.10 постановки tester-I3-T6)
# --------------------------------------------------------------------------- #
class TestUpsertBeforeEnsureCollection:
    """``upsert`` до ``ensure_collection`` — диагностика, а не автосоздание.

    Поведение зафиксировано в docstring ``QdrantVectorStore.upsert``:
    коллекция не создаётся «на лету» (F-2 — схему инициализирует только
    composition root), отсутствие коллекции — ``VectorStoreUnavailableError``
    с текстом ``collection is not created``.
    """

    def test_upsert_does_not_auto_create_collection(self) -> None:
        client = QdrantClient(path=":memory:")
        store = QdrantVectorStore(_settings(), client=client)

        with pytest.raises(
            VectorStoreUnavailableError, match="collection is not created"
        ):
            store.upsert([_point()])

        # Ни коллекции, ни частичной записи: диагностика не имеет побочных
        # эффектов (иначе кривой ENV «оживал» бы первой записью).
        assert client.collection_exists(store._collection) is False


class TestDeleteAndStatsIsolation:
    """Пп. 2.4.3–2.4.4: пустой delete и чужая сессия не трогают состояние."""

    def test_delete_without_matches_returns_zero_and_keeps_state(self) -> None:
        store = _store()
        store.ensure_collection()
        store.upsert([_point(sequence=index) for index in range(3)])
        before = [
            hit.chunk_id
            for hit in store.search(_vector([1.0]), _filters(), top_k=10)
        ]

        removed = store.delete(_filters(document_id="no-such-doc"))

        assert removed == 0
        assert store.stats(_filters()).points == 3
        after = [
            hit.chunk_id
            for hit in store.search(_vector([1.0]), _filters(), top_k=10)
        ]
        assert after == before

    def test_stats_in_foreign_session_returns_zero_and_keeps_source(self) -> None:
        store = _store()
        store.ensure_collection()
        store.upsert([_point(sequence=index) for index in range(2)])
        foreign = _filters(session_id="session-foreign")

        assert store.stats(foreign).points == 0
        assert store.search(_vector([1.0]), foreign, top_k=10) == []
        assert (
            store.search_hybrid(
                _vector([1.0]), _sparse(a=1.0), foreign, top_k=10
            )
            == []
        )
        # Исходная сессия не задета «пустыми» запросами соседа.
        assert store.stats(_filters()).points == 2


class TestFilterNarrowing:
    """П. 2.4.10: ``document_id``/``document_version``/``block_types`` сужают выдачу."""

    def test_document_version_narrows_dense_hybrid_and_stats(self) -> None:
        store = _store()
        store.ensure_collection()
        v1 = [
            _point(sequence=0, payload={"document_version": 1}),
            _point(sequence=1, payload={"document_version": 1}),
        ]
        v2 = _point(sequence=0, payload={"document_version": 2})
        store.upsert(v1 + [v2])

        first = _filters(document_version=1)
        second = _filters(document_version=2)

        assert store.stats(first).points == 2
        assert store.stats(second).points == 1
        assert {hit.chunk_id for hit in store.search(_vector([1.0]), first, 10)} == {
            point.payload["chunk_id"] for point in v1
        }
        assert [
            hit.chunk_id for hit in store.search(_vector([1.0]), second, 10)
        ] == [v2.payload["chunk_id"]]
        assert {
            hit.chunk_id
            for hit in store.search_hybrid(
                _vector([1.0]), _sparse(a=1.0), first, top_k=10
            )
        } == {point.payload["chunk_id"] for point in v1}

    def test_document_id_and_block_types_narrow_hybrid_and_stats(self) -> None:
        store = _store()
        store.ensure_collection()
        target = _point(
            sequence=0,
            payload={"document_id": "doc-a", "block_type": "text"},
        )
        other_document = _point(
            sequence=1,
            payload={"document_id": "doc-b", "block_type": "text"},
        )
        other_block = _point(
            sequence=2,
            payload={"document_id": "doc-a", "block_type": "table"},
        )
        store.upsert([target, other_document, other_block])

        both = _filters(document_id="doc-a", block_types=("text",))
        assert store.stats(both).points == 1
        assert [
            hit.chunk_id
            for hit in store.search_hybrid(
                _vector([1.0]), _sparse(a=1.0), both, top_k=10
            )
        ] == [target.payload["chunk_id"]]
        assert [
            hit.chunk_id for hit in store.search(_vector([1.0]), both, 10)
        ] == [target.payload["chunk_id"]]

        # Каждое поле сужает независимо: document_id без block_types → 2 точки,
        # block_types без document_id → 2 точки.
        assert store.stats(_filters(document_id="doc-a")).points == 2
        assert store.stats(_filters(block_types=("text",))).points == 2


class TestHybridRrfValidation:
    """П. 2.4.6: ``rrf_k <= 0`` — ``ConfigurationError`` без обращения к Qdrant."""

    def test_non_positive_rrf_k_is_rejected_before_rpc(self) -> None:
        client = _NoRpcClient()
        store = QdrantVectorStore(_settings(), client=client)

        with pytest.raises(ConfigurationError, match="rrf_k"):
            store.search_hybrid(
                _vector([1.0]),
                _sparse(a=1.0),
                _filters(),
                top_k=5,
                rrf_k=0,
            )

        # D-01: сейчас ``fuse_rrf`` вызывается после двух ``query_points``,
        # поэтому список не пуст. Тест красный до исправления адаптера.
        assert client.calls == []


class TestHybridRrfValidationRegressions:
    """D-01: ``rrf_k`` валидируется до RPC, порядок проверок зафиксирован."""

    @pytest.mark.parametrize("rrf_k", [0, -1, -60])
    def test_non_positive_rrf_k_makes_no_rpc(self, rrf_k: int) -> None:
        client = _NoRpcClient()
        store = QdrantVectorStore(_settings(), client=client)

        with pytest.raises(ConfigurationError, match="rrf_k must be greater than 0"):
            store.search_hybrid(
                _vector([1.0]),
                _sparse(a=1.0),
                _filters(),
                top_k=5,
                prefetch=5,
                rrf_k=rrf_k,
            )

        assert client.calls == []

    def test_non_finite_query_is_reported_before_rrf_k(self) -> None:
        """Порядок: non-finite (R-2) → ``top_k/prefetch`` → ``rrf_k`` (D-01)."""
        client = _NoRpcClient()
        store = QdrantVectorStore(_settings(), client=client)

        with pytest.raises(ConfigurationError, match="non-finite"):
            store.search_hybrid(
                _vector([float("nan")]),
                _sparse(a=1.0),
                _filters(),
                top_k=5,
                rrf_k=0,
            )

        assert client.calls == []

    def test_zero_top_k_short_circuits_before_rrf_k(self) -> None:
        """``top_k <= 0`` — пустая выдача без ошибки и без RPC (R-4 выше D-01)."""
        client = _NoRpcClient()
        store = QdrantVectorStore(_settings(), client=client)

        assert store.search_hybrid(
            _vector([1.0]),
            _sparse(a=1.0),
            _filters(),
            top_k=0,
            rrf_k=0,
        ) == []
        assert client.calls == []

    def test_invalid_rrf_k_does_not_mask_unavailable_store(self) -> None:
        """Ошибка конфигурации побеждает сетевую: недоступность не маскирует её."""
        store = QdrantVectorStore(
            _settings(),
            client=_FailingClient(
                ResponseHandlingException("http://user:pass@host:6333")
            ),
        )

        with pytest.raises(ConfigurationError, match="rrf_k"):
            store.search_hybrid(
                _vector([1.0]),
                _sparse(a=1.0),
                _filters(),
                top_k=5,
                rrf_k=-1,
            )


class TestCompositionLaziness:
    """ТЕХ-9: импорт composition root не тянет ``qdrant_client``."""

    def test_composition_import_does_not_import_qdrant_client(self) -> None:
        code = (
            "import sys\n"
            "import rag_parser.api.composition as composition\n"
            "if 'qdrant_client' in sys.modules:\n"
            "    raise SystemExit('qdrant_client imported by composition')\n"
            "if not hasattr(composition, 'get_services'):\n"
            "    raise SystemExit('composition is broken')\n"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr or completed.stdout


class TestEnvironmentExamples:
    """П. 2.3: qdrant — явный opt-in, примеры ENV и README согласованы."""

    def test_env_example_enables_qdrant_explicitly(self) -> None:
        example = (REPO_ROOT / "rag_parser" / ".env.example").read_text(
            encoding="utf-8"
        )

        assert "VECTOR_STORE=qdrant" in example

    def test_qdrant_readme_explains_memory_default(self) -> None:
        readme = (REPO_ROOT / "deploy" / "qdrant" / "README.md").read_text(
            encoding="utf-8"
        )

        assert "VECTOR_STORE=qdrant" in readme
        assert "memory" in readme


# --------------------------------------------------------------------------- #
# 11. Повторная приёмка I3-T6 (D-01/D-02): независимая проверка всех точек
#     маппинга транспорта и порядка проверок в search_hybrid
# --------------------------------------------------------------------------- #
SECRET_TRANSPORT = "http://user:pass@host:6333 api_key=SECRET"


def _assert_clean_transport_chain(error: VectorStoreUnavailableError) -> None:
    """Ни причина, ни контекст, ни трейс не несут URL/пароль/ключ (D-02)."""
    assert error.__cause__ is None
    assert error.__context__ is None
    # Контекста нет вовсе — «скрывать» его флагом не требуется.
    assert error.__suppress_context__ is False
    rendered = " ".join(
        (str(error), repr(error), "".join(traceback.format_exception(error)))
    )
    for secret in ("http://", "user:pass", "SECRET", "api_key", "6333"):
        assert secret not in rendered, f"{secret!r} leaked into {rendered!r}"
    assert "vector store is unavailable" in str(error)


class TestTransportMappingPointsAreSanitized:
    """Все операции, маппящие транспорт, отдают ошибку с пустой цепочкой."""

    def _case(self, name: str) -> object:
        """Готовит хранилище и вызов, падающий транспортом на нужном RPC."""
        error = ResponseHandlingException(SECRET_TRANSPORT)

        if name.startswith("ensure_collection"):
            inner = QdrantClient(path=":memory:")
            method = name.split("_", 2)[2]
            if method == "get_collection":
                # Существующая коллекция: ensure_collection идёт в _verify_schema.
                inner.create_collection(
                    collection_name="existing",
                    vectors_config={
                        DENSE_VECTOR_NAME: models.VectorParams(
                            size=DIMENSION, distance=models.Distance.COSINE
                        )
                    },
                    sparse_vectors_config={
                        SPARSE_VECTOR_NAME: models.SparseVectorParams()
                    },
                )
                store = QdrantVectorStore(
                    _settings(QDRANT_COLLECTION="existing"),
                    client=_FailingMethodClient(inner, method, error),
                )
            else:
                store = QdrantVectorStore(
                    _settings(), client=_FailingMethodClient(inner, method, error)
                )
            return store.ensure_collection

        inner = QdrantClient(path=":memory:")
        store = QdrantVectorStore(_settings(), client=inner)
        store.ensure_collection()
        method = {
            "search": "query_points",
            "search_hybrid": "query_points",
            "delete": "delete",
            "delete_count": "count",
            "stats": "count",
            "upsert": "upsert",
        }[name]
        store._client = _FailingMethodClient(inner, method, error)
        calls = {
            "search": lambda: store.search(_vector([1.0]), _filters(), top_k=5),
            "search_hybrid": lambda: store.search_hybrid(
                _vector([1.0]), _sparse(a=1.0), _filters(), top_k=5
            ),
            "delete": lambda: store.delete(_filters()),
            "delete_count": lambda: store.delete(_filters()),
            "stats": lambda: store.stats(_filters()),
            "upsert": lambda: store.upsert([_point()]),
        }
        return calls[name]

    @pytest.mark.parametrize(
        "name",
        [
            "search",
            "search_hybrid",
            "delete",
            "delete_count",
            "stats",
            "upsert",
            "ensure_collection_create_collection",
            "ensure_collection_create_payload_index",
            "ensure_collection_get_collection",
        ],
    )
    def test_every_mapping_point_clears_exception_chain(self, name: str) -> None:
        call = self._case(name)

        with pytest.raises(VectorStoreUnavailableError) as excinfo:
            call()

        _assert_clean_transport_chain(excinfo.value)


class TestSearchHybridCheckOrder:
    """D-01: порядок ``check_filters → non-finite → top_k/prefetch → rrf_k → RPC``."""

    def test_incomplete_scope_wins_over_invalid_rrf_k(self) -> None:
        client = _NoRpcClient()
        store = QdrantVectorStore(_settings(), client=client)

        with pytest.raises(ConfigurationError, match="tenant_id"):
            store.search_hybrid(
                _vector([1.0]),
                _sparse(a=1.0),
                RetrievalFilters(session_id=SESSION_ID),
                top_k=5,
                rrf_k=0,
            )

        assert client.calls == []

    def test_empty_prefetch_wins_over_invalid_rrf_k(self) -> None:
        client = _NoRpcClient()
        store = QdrantVectorStore(_settings(), client=client)

        assert (
            store.search_hybrid(
                _vector([1.0]),
                _sparse(a=1.0),
                _filters(),
                top_k=5,
                prefetch=0,
                rrf_k=-1,
            )
            == []
        )
        assert client.calls == []
