"""Live-интеграция ``QdrantVectorStore`` с настоящим сервером Qdrant (I3-T2).

Запускается только по явному маркеру::

    pytest -m integration rag_parser/tests/integration/test_qdrant_server.py

Если ``QDRANT_URL`` недоступен, модуль пропускается целиком (AC-10:
offline-прогон ``-m "not integration"`` не требует Docker и сети).
Локальный режим проверяется отдельно в ``tests/test_qdrant_store_contract.py``
и ``tests/test_qdrant_store_specific.py``.

Отличие сервера от local mode (RESEARCH 02): payload-индексы реально создаются,
``modifier=IDF`` работает на сервере ≥ 1.10, ``count(exact=True)`` — точный.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

pytest.importorskip(
    "qdrant_client",
    reason="qdrant-client is not installed (embeddings extra)",
)

from qdrant_client import QdrantClient  # noqa: E402

from rag_parser.core.config import settings as default_settings  # noqa: E402
from rag_parser.core.ports import RetrievalFilters, SparseVector  # noqa: E402
from rag_parser.infrastructure.vector_store.qdrant import (  # noqa: E402
    QdrantVectorStore,
)
from rag_parser.tests.vector_store_contract import (  # noqa: E402
    VectorStoreContract,
)

pytestmark = pytest.mark.integration

DIMENSION = 8
PROBE_TIMEOUT_S = 2


def _api_key() -> str | None:
    return default_settings.QDRANT_API_KEY.get_secret_value() or None


def _probe_server() -> tuple[QdrantClient | None, str | None, str | None]:
    """Пробует подключиться к серверу; возвращает (client, версия, класс ошибки).

    Аналог ``qdrant_healthcheck``: один лёгкий вызов ``get_collections``.
    Любая ошибка транспорта — повод пропустить модуль, а не падать.
    """
    try:
        client = QdrantClient(
            url=default_settings.QDRANT_URL,
            api_key=_api_key(),
            timeout=PROBE_TIMEOUT_S,
            check_compatibility=False,
        )
        client.get_collections()
        version = client.get_server_version()
    except Exception as exc:  # noqa: BLE001 - проба доступности, причину не логируем
        # L-03: наружу отдаём только класс ошибки, не str(exc).
        return None, None, type(exc).__name__
    return client, str(version), None


_SERVER, _VERSION, _ERROR_CLASS = _probe_server()

if _SERVER is None:
    pytest.skip(
        f"Qdrant server is not reachable (error_class={_ERROR_CLASS})",
        allow_module_level=True,
    )


def _version_tuple(version: str) -> tuple[int, ...]:
    """``1.10.1`` → ``(1, 10, 1)`` для сравнения возможностей сервера."""
    parts = []
    for chunk in version.split("."):
        digits = "".join(char for char in chunk if char.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


#: Коллекции, созданные тестами модуля: удаляются после прогона.
_CREATED: list[str] = []


@pytest.fixture(scope="module", autouse=True)
def _cleanup_collections():
    yield
    for collection in _CREATED:
        try:
            _SERVER.delete_collection(collection)
        except Exception:  # noqa: BLE001 - уборка не должна ронять прогон
            pass


def _settings(**overrides) -> SimpleNamespace:
    collection = f"live_{uuid.uuid4().hex}"
    _CREATED.append(collection)
    values = {
        "EMBEDDING_DIM": DIMENSION,
        "QDRANT_COLLECTION": collection,
        "QDRANT_SPARSE_IDF": False,
        "QDRANT_MODE": "server",
        "QDRANT_URL": default_settings.QDRANT_URL,
        "QDRANT_API_KEY": default_settings.QDRANT_API_KEY,
        "QDRANT_TIMEOUT_S": 10.0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class TestQdrantServerContract(VectorStoreContract):
    """Тот же контракт порта, но на живом сервере."""

    def make_store(self) -> QdrantVectorStore:
        return QdrantVectorStore(_settings(), client=_SERVER)


@pytest.mark.skipif(
    _version_tuple(_VERSION) < (1, 10, 0),
    reason="modifier=IDF requires Qdrant server >= 1.10",
)
class TestIdfModifier:
    """``modifier=IDF`` на сервере: схема создаётся и поиск работает."""

    def test_sparse_idf_collection_round_trip(self) -> None:
        store = QdrantVectorStore(
            _settings(QDRANT_SPARSE_IDF=True), client=_SERVER
        )
        store.ensure_collection()

        info = _SERVER.get_collection(store._collection)
        modifier = info.config.params.sparse_vectors["sparse"].modifier
        assert modifier == "idf"

        hits = store.search_hybrid(
            [1.0] + [0.0] * (DIMENSION - 1),
            SparseVector(indices=(97,), values=(1.0,)),
            RetrievalFilters.scoped("s", "t", "sp"),
            top_k=5,
        )
        assert hits == []
