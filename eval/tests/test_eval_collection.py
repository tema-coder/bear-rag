"""Тесты lifecycle eval-коллекции: имя, создание, проверка, cleanup (REQ-6/24).

Offline-часть работает без Qdrant; ``:memory:`` проверяет логику харнесса, но
**не** HNSW/payload — в local mode Qdrant отдаёт захардкоженные 16/100 и пустой
``payload_schema`` (research-05 §2.3), поэтому проверки там помечены как
skipped. Реальные HNSW/payload/адаптер проверяются только в
``@pytest.mark.integration`` на живом сервере ``127.0.0.1:6333``.
"""

from __future__ import annotations

import os
import socket
import warnings
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest

from eval.config import EvalConfig, config_hash
from eval.store.client import build_eval_client, is_local_client
from eval.store.collection import (
    EVAL_COLLECTION_RE,
    HNSW_EF_CONSTRUCT,
    HNSW_M,
    CollectionActuals,
    create_eval_collection,
    delete_eval_collections,
    ensure_eval_collection,
    ensure_payload_indexes,
    eval_collection_name,
    read_collection_actuals,
    require_eval_name,
    verify_eval_collection,
)
from rag_parser.core.errors import ConfigurationError, VectorStoreUnavailableError
from rag_parser.infrastructure.vector_store.schema import PAYLOAD_INDEXES

QDRANT_HOST = "127.0.0.1"
QDRANT_PORT = 6333


def _digest(char: str = "a") -> str:
    return char * 64


def _canonical(char: str = "a") -> str:
    return "rag_eval_" + _digest(char)


def _qdrant_available() -> bool:
    try:
        with socket.create_connection((QDRANT_HOST, QDRANT_PORT), timeout=1):
            return True
    except OSError:
        return False


def _live_skip_reason() -> str | None:
    """Причина пропуска live-тестов (None — можно запускать).

    Live-тесты работают с настоящим Qdrant, поэтому включаются только явным
    ``EVAL_LIVE_QDRANT=1``: обычный ``pytest eval/tests`` не должен трогать
    живые коллекции (инцидент E3-T3b).
    """
    if os.environ.get("EVAL_LIVE_QDRANT") != "1":
        return "live Qdrant tests disabled: set EVAL_LIVE_QDRANT=1"
    if not _qdrant_available():
        return f"Qdrant is not running on {QDRANT_HOST}:{QDRANT_PORT}"
    return None


_LIVE_SKIP_REASON = _live_skip_reason()


def _integration_config() -> EvalConfig:
    """Конфиг только для integration-теста: имя не совпадает с боевым прогоном."""
    return EvalConfig(chunkers=("integration-test",), chunk_size=64, overlap=8)


def _assert_collection_empty(client, name: str) -> None:
    """Guard: не удалять непустую коллекцию (инцидент E3-T3b).

    Тест создаёт пустую коллекцию и вправе удалить только её. Если в
    коллекции есть точки — значит имя пересеклось с боевой, и удаление
    недопустимо: падаем с внятным сообщением, ничего не удаляя.
    """
    if not client.collection_exists(name):
        return
    points = int(client.count(collection_name=name, exact=True).count)
    if points > 0:
        raise AssertionError(
            f"refusing to delete non-empty collection {name!r} "
            f"({points} points); check the test collection name"
        )


class _FakeClient:
    """Минимальный клиент для offline-проверки cleanup-фильтра."""

    def __init__(
        self, names: list[str], counts: dict[str, int] | None = None
    ) -> None:
        self.names = list(names)
        self.counts = dict(counts or {})
        self.deleted: list[str] = []

    def get_collections(self):
        return SimpleNamespace(
            collections=[SimpleNamespace(name=name) for name in self.names]
        )

    def delete_collection(self, collection_name: str) -> bool:
        self.deleted.append(collection_name)
        self.names.remove(collection_name)
        return True

    def collection_exists(self, name: str) -> bool:
        return name in self.names

    def count(self, collection_name: str, exact: bool = False):
        return SimpleNamespace(count=self.counts.get(collection_name, 0))


@pytest.fixture()
def local_client():
    """``:memory:``-клиент: offline, без Docker и сети."""
    from qdrant_client import QdrantClient

    client = QdrantClient(location=":memory:")
    try:
        yield client
    finally:
        client.close()


# --- Имя коллекции ----------------------------------------------------------


def test_require_eval_name_accepts_canonical_name() -> None:
    name = _canonical("a")
    assert require_eval_name(name) == name


@pytest.mark.parametrize(
    "name",
    [
        "rag_dev",
        "rag_eval_backup",
        "rag_eval_" + "A" * 64,
        "rag_eval_" + "a" * 63,
        "rag_eval_" + "a" * 65,
        "rag_eval_" + "g" * 64,
        "RAG_EVAL_" + "a" * 64,
        "",
        None,
    ],
)
def test_require_eval_name_rejects_non_canonical(name) -> None:
    with pytest.raises(ConfigurationError):
        require_eval_name(name)


def test_eval_collection_name_is_full_sha256() -> None:
    config = EvalConfig()
    name = eval_collection_name(config, chunker="recursive")
    assert EVAL_COLLECTION_RE.fullmatch(name)
    assert name == "rag_eval_" + config_hash(config, chunker="recursive")
    assert len(name) == len("rag_eval_") + 64


def test_eval_collection_name_changes_with_chunk_size() -> None:
    first = eval_collection_name(EvalConfig(chunk_size=200), chunker="recursive")
    second = eval_collection_name(EvalConfig(chunk_size=256), chunker="recursive")
    assert first != second


def test_chunk_size_200_to_300_changes_hash_and_collection() -> None:
    """AC-2: смена ``chunk_size`` 200→300 — другой hash и другая коллекция.

    Только конфиг, без индексации: warm-прогон не должен переиспользовать
    коллекцию с другим ``config_hash``.
    """
    base = EvalConfig(chunk_size=200)
    changed = EvalConfig(chunk_size=300)
    base_hash = config_hash(base, chunker="recursive")
    changed_hash = config_hash(changed, chunker="recursive")
    assert base_hash != changed_hash
    assert eval_collection_name(base, chunker="recursive") == "rag_eval_" + base_hash
    assert (
        eval_collection_name(changed, chunker="recursive")
        == "rag_eval_" + changed_hash
    )
    assert eval_collection_name(
        base, chunker="recursive"
    ) != eval_collection_name(changed, chunker="recursive")


def test_eval_collection_name_changes_with_chunker() -> None:
    config = EvalConfig()
    assert eval_collection_name(config, chunker="recursive") != eval_collection_name(
        config, chunker="token"
    )


def test_eval_collection_name_requires_chunker() -> None:
    with pytest.raises(ConfigurationError):
        eval_collection_name(EvalConfig(), chunker="")


# --- Cleanup ----------------------------------------------------------------


def test_delete_eval_collections_only_canonical() -> None:
    canonical = [_canonical("b"), _canonical("c")]
    suspicious = ["rag_eval_backup", "rag_eval_" + "d" * 63]
    fake = _FakeClient([*canonical, *suspicious, "rag_dev"])

    deleted = delete_eval_collections(fake)

    assert deleted == canonical
    assert fake.deleted == canonical
    assert set(fake.names) == {*suspicious, "rag_dev"}


def test_delete_eval_collections_by_name() -> None:
    target = _canonical("e")
    other = _canonical("f")
    fake = _FakeClient([target, other, "rag_dev"])

    assert delete_eval_collections(fake, name=target) == [target]
    assert fake.deleted == [target]
    assert set(fake.names) == {other, "rag_dev"}


def test_delete_eval_collections_rejects_non_canonical_name() -> None:
    fake = _FakeClient(["rag_dev", _canonical("a")])

    with pytest.raises(ConfigurationError):
        delete_eval_collections(fake, name="rag_dev")
    assert fake.deleted == []


def test_guard_refuses_to_delete_non_empty_collection() -> None:
    name = _canonical("7")
    fake = _FakeClient([name], counts={name: 5})

    with pytest.raises(AssertionError, match="refusing to delete non-empty"):
        _assert_collection_empty(fake, name)
    assert fake.deleted == []
    assert fake.names == [name]


def test_guard_allows_empty_collection() -> None:
    name = _canonical("8")
    fake = _FakeClient([name])

    _assert_collection_empty(fake, name)
    assert fake.deleted == []


def test_guard_ignores_missing_collection() -> None:
    _assert_collection_empty(_FakeClient([]), _canonical("9"))


# --- Клиент -----------------------------------------------------------------


def test_build_eval_client_requires_explicit_local_flag() -> None:
    from rag_parser.core.config import Settings

    settings = Settings(QDRANT_MODE="local", QDRANT_LOCAL_PATH="")
    with pytest.raises(ConfigurationError):
        build_eval_client(settings)


def test_build_eval_client_allows_local_for_tests() -> None:
    from rag_parser.core.config import Settings

    settings = Settings(QDRANT_MODE="local", QDRANT_LOCAL_PATH="")
    client = build_eval_client(settings, allow_local=True)
    try:
        assert is_local_client(client) is True
    finally:
        client.close()


def test_build_eval_client_unavailable_message_has_no_url() -> None:
    from rag_parser.core.config import Settings

    settings = Settings(
        QDRANT_MODE="server",
        QDRANT_URL="http://127.0.0.1:1",
        QDRANT_TIMEOUT_S=1,
    )
    with pytest.raises(VectorStoreUnavailableError) as excinfo:
        build_eval_client(settings)
    message = str(excinfo.value)
    assert "127.0.0.1" not in message
    assert "http" not in message


# --- Local mode: create/verify ---------------------------------------------


def test_create_and_verify_in_local_mode(local_client) -> None:
    digest = _digest("e")
    name = "rag_eval_" + digest

    create_eval_collection(
        local_client,
        name,
        dim=8,
        config_hash=digest,
        metadata={"run": "test"},
    )
    with pytest.warns(RuntimeWarning, match="skipped"):
        actual = verify_eval_collection(
            local_client,
            name,
            dim=8,
            config_hash=digest,
        )

    assert isinstance(actual, CollectionActuals)
    assert actual.name == name
    assert actual.dim == 8
    assert actual.distance.lower() == "cosine"
    assert actual.sparse_present is True
    assert actual.sparse_modifier is None
    assert actual.hnsw_m == HNSW_M
    assert actual.ef_construct == HNSW_EF_CONSTRUCT
    assert actual.hnsw_ef is None
    assert actual.effective_ef == HNSW_EF_CONSTRUCT
    assert actual.config_hash == digest
    assert actual.metadata["run"] == "test"
    # local mode: Qdrant не создаёт payload-индексы — проверка пропущена.
    assert actual.payload_indexes == {}
    assert actual.points_count == 0
    assert actual.status
    assert actual.local_mode is True


def test_ensure_eval_collection_is_idempotent_in_local(local_client) -> None:
    digest = _digest("f")
    name = "rag_eval_" + digest

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = ensure_eval_collection(
            local_client, name, dim=8, config_hash=digest
        )
        second = ensure_eval_collection(
            local_client, name, dim=8, config_hash=digest
        )

    assert first.dim == second.dim == 8
    assert local_client.collection_exists(name) is True


def test_create_eval_collection_rejects_existing(local_client) -> None:
    digest = _digest("1")
    name = "rag_eval_" + digest
    create_eval_collection(local_client, name, dim=8, config_hash=digest)

    with pytest.raises(ConfigurationError, match="already exists"):
        create_eval_collection(local_client, name, dim=8, config_hash=digest)


def test_verify_rejects_dim_mismatch_in_local(local_client) -> None:
    digest = _digest("2")
    name = "rag_eval_" + digest
    create_eval_collection(local_client, name, dim=8, config_hash=digest)

    with pytest.warns(RuntimeWarning):
        with pytest.raises(ConfigurationError, match="dense size"):
            verify_eval_collection(
                local_client, name, dim=16, config_hash=digest
            )


def test_verify_rejects_missing_collection(local_client) -> None:
    with pytest.raises(ConfigurationError, match="not created"):
        verify_eval_collection(
            local_client,
            _canonical("3"),
            dim=8,
            config_hash=_digest("3"),
        )


def test_create_does_not_mutate_metadata_input(local_client) -> None:
    digest = _digest("4")
    name = "rag_eval_" + digest
    metadata = {"run": "x"}

    create_eval_collection(
        local_client,
        name,
        dim=8,
        config_hash=digest,
        metadata=metadata,
    )

    assert metadata == {"run": "x"}
    stored = local_client.get_collection(name).config.metadata
    assert stored == {
        "config_hash": digest,
        "hnsw_m": HNSW_M,
        "hnsw_ef_construct": HNSW_EF_CONSTRUCT,
        "sparse_idf": False,
        "run": "x",
    }


def test_read_collection_actuals_effective_ef_uses_prefetch(local_client) -> None:
    digest = _digest("5")
    name = "rag_eval_" + digest
    create_eval_collection(local_client, name, dim=8, config_hash=digest)

    actual = read_collection_actuals(local_client, name, prefetch=150)

    assert actual.ef_construct == HNSW_EF_CONSTRUCT
    assert actual.hnsw_ef is None
    assert actual.effective_ef == 150


def test_collection_actuals_is_frozen(local_client) -> None:
    digest = _digest("6")
    name = "rag_eval_" + digest
    create_eval_collection(local_client, name, dim=8, config_hash=digest)
    actual = read_collection_actuals(local_client, name)

    with pytest.raises(FrozenInstanceError):
        actual.dim = 1  # type: ignore[misc]


def test_ensure_payload_indexes_requires_canonical_name(local_client) -> None:
    with pytest.raises(ConfigurationError):
        ensure_payload_indexes(local_client, "rag_dev")


# --- Integration: живой Qdrant ---------------------------------------------


@pytest.mark.integration
@pytest.mark.skipif(
    _LIVE_SKIP_REASON is not None, reason=_LIVE_SKIP_REASON or ""
)
def test_live_eval_collection_lifecycle() -> None:
    from rag_parser.core.config import Settings
    from rag_parser.infrastructure.vector_store.qdrant import QdrantVectorStore

    dim = 8
    settings = Settings(
        QDRANT_MODE="server",
        QDRANT_URL=f"http://{QDRANT_HOST}:{QDRANT_PORT}",
        QDRANT_TIMEOUT_S=10,
        EMBEDDING_DIM=dim,
    )
    client = build_eval_client(settings)
    config = _integration_config()
    name = eval_collection_name(config, chunker="integration-test")
    # Имя тестовой коллекции не должно совпадать с боевой (E3-T3b).
    run_name = eval_collection_name(EvalConfig(), chunker="recursive")
    assert name != run_name, (
        "integration test must not reuse the run collection "
        f"{run_name!r}"
    )
    digest = name[len("rag_eval_"):]

    def rag_dev_count() -> int | None:
        if not client.collection_exists("rag_dev"):
            return None
        return int(client.count(collection_name="rag_dev", exact=True).count)

    before = rag_dev_count()
    try:
        # Чистый старт даже после упавшего предыдущего прогона.
        _assert_collection_empty(client, name)
        delete_eval_collections(client, name=name)

        actual = ensure_eval_collection(
            client, name, dim=dim, config_hash=digest
        )

        assert actual.dim == dim
        assert actual.distance.lower() == "cosine"
        assert actual.sparse_present is True
        assert actual.sparse_modifier is None
        assert (actual.hnsw_m, actual.ef_construct) == (
            HNSW_M,
            HNSW_EF_CONSTRUCT,
        )
        assert actual.hnsw_ef is None
        assert actual.effective_ef == max(
            HNSW_EF_CONSTRUCT, config.prefetch
        )
        assert actual.config_hash == digest
        assert actual.payload_indexes == dict(PAYLOAD_INDEXES)
        assert actual.points_count == 0
        assert actual.created_at is not None
        assert actual.qdrant_server_version is not None
        assert actual.qdrant_server_version.startswith("1.")
        assert actual.local_mode is False

        # Прод-адаптер принимает коллекцию без пересоздания (REQ-6, §2.2).
        before_info = client.get_collection(name)
        created_before = before_info.created_at
        metadata_before = dict(before_info.config.metadata or {})
        QdrantVectorStore(
            settings, client=client, collection=name
        ).ensure_collection()
        after_info = client.get_collection(name)
        assert after_info.created_at == created_before
        assert dict(after_info.config.metadata or {}) == metadata_before

        assert rag_dev_count() == before

        _assert_collection_empty(client, name)
        assert delete_eval_collections(client, name=name) == [name]
        assert client.collection_exists(name) is False
        assert rag_dev_count() == before
    finally:
        # Живые тесты не оставляют за собой коллекций, но непустую не удаляют.
        try:
            if client.collection_exists(name):
                _assert_collection_empty(client, name)
                client.delete_collection(collection_name=name)
        finally:
            client.close()
