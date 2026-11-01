"""``QdrantVectorStore`` — реализация порта ``VectorStore`` на Qdrant (REQ-7, REQ-8).

Эталон семантики — :class:`rag_parser.infrastructure.vector_store.memory.InMemoryVectorStore`:
те же фильтры, тот же порядок выдачи, та же клиентская фузия RRF, та же
дедупликация по ``payload["chunk_id"]``. Контракт зафиксирован в
``rag_parser/tests/vector_store_contract.py`` и прогоняется на обоих бэкендах.

Инварианты (R-1…R-4, RESEARCH 02):

* **R-1:** ``check_filters`` — первая строка каждого метода порта и
  :func:`_to_filter`: неполный скоуп ``session_id``/``tenant_id``/``space_id``
  → ``ConfigurationError`` **до** любого RPC;
* **R-2:** нефинитный компонент dense/sparse запроса (``nan``/``inf``) →
  ``ConfigurationError`` до RPC: иначе Qdrant вернул бы ``nan``-скоры;
* **R-3:** фильтр — всегда три обязательных ``must`` c ``MatchValue`` по
  ``session_id``/``tenant_id``/``space_id`` (серверная фильтрация, не
  пост-фильтрация), плюс ``document_id``/``document_version`` и
  ``MatchAny`` по ``block_types`` при их наличии;
* **R-4:** ``top_k``/``prefetch`` приходят уже зажатыми из ``SearchService``;
  здесь только ``<= 0 → []`` (никаких «вернуть всё»);
* ``ensure_collection`` вызывается **только** из composition root (F-2);
* два отдельных ``query_points`` (dense и sparse) и клиентский
  :func:`fuse_rrf`: нативная фузия Qdrant не отдаёт компонентные скоры,
  а они нужны UI (RESEARCH 02 §A.3);
* ``delete`` считает ``count(exact=True)`` до удаления — Qdrant не возвращает
  число удалённых точек (RESEARCH 02 §A.8);
* ошибки транспорта → :class:`VectorStoreUnavailableError` **без** URL и
  ``api_key`` в тексте; исходное исключение не цепляется как ``__cause__``
  (его ``str`` может содержать ``http://user:pass@host``);
* входные ``VectorPoint``/payload/последовательности не мутируются
  (REQ-22): payload глубоко копируется на входе и на выходе.

Импорт ``qdrant_client`` на уровне модуля разрешён **только** здесь
(TECH-9): пакет :mod:`rag_parser.infrastructure.vector_store` экспортирует
класс лениво (PEP 562), а фабрика импортирует ветку внутри функции.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Callable, Dict, Final, Iterable, List, Sequence, Tuple, TypeVar

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from rag_parser.core.errors import ConfigurationError, VectorStoreUnavailableError
from rag_parser.core.ports import (
    IndexStats,
    RetrievalFilters,
    SearchHit,
    SparseVector,
    VectorPoint,
    VectorStore,
)
from rag_parser.infrastructure.vector_store.filters import (
    SCOPE_FIELDS,
    check_filters,
    check_payload,
)
from rag_parser.infrastructure.vector_store.rrf import (
    DEFAULT_RRF_K,
    check_rrf_k,
    fuse_rrf,
)
from rag_parser.infrastructure.vector_store.schema import (
    DENSE_VECTOR_NAME,
    DISTANCE,
    PAYLOAD_INDEXES,
    SPARSE_VECTOR_NAME,
    CollectionSpec,
    collection_spec,
)

__all__ = ["QdrantVectorStore", "UPSERT_BATCH_SIZE", "create_client"]

#: Размер пачки ``upsert`` (точек за один RPC). Payload точки A.3 ≈33 КБ
#: (16 ключей, включая ``text``/``text_for_embedding``), поэтому 64 × 33 КБ ≈
#: 2 МБ — с большим запасом до серверного лимита запроса (~32 МБ по умолчанию,
#: AC-8). Документ на ``MAX_CHUNKS_PER_DOCUMENT`` = 10 000 чанков уходит
#: 157 пачками вместо одного ~330 МБ запроса, который Qdrant отверг бы.
UPSERT_BATCH_SIZE: Final[int] = 64

#: Схемы payload-индексов A.2 в терминах ``qdrant_client.models``.
_PAYLOAD_SCHEMAS: Final[Dict[str, "models.PayloadSchemaType"]] = {
    "keyword": models.PayloadSchemaType.KEYWORD,
    "integer": models.PayloadSchemaType.INTEGER,
}

#: Ошибки транспорта/сервера, которые обязаны стать
#: ``VectorStoreUnavailableError``. ``ResponseHandlingException`` оборачивает
#: ``httpx``-ошибки (connection refused, TLS, timeout), ``UnexpectedResponse`` —
#: не-2xx ответы (404 коллекции, 5xx), ``OSError`` — сбои файлового local-режима.
_TRANSPORT_ERRORS: Final[Tuple[type[BaseException], ...]] = (
    ResponseHandlingException,
    UnexpectedResponse,
    OSError,
)

#: Диагностика отсутствующей коллекции (без URL и ключа).
_NO_COLLECTION: Final[str] = "collection is not created"

_T = TypeVar("_T")


def _unavailable(operation: str) -> VectorStoreUnavailableError:
    """Ошибка транспорта с безопасным текстом (без URL/ключа/причины).

    Причина намеренно не пересказывается: ``str`` исходного исключения может
    содержать ``http://user:pass@host`` или ``api_key``. Поднимать её нужно
    **вне** ``except`` — через :func:`_call`: ``raise ... from None`` внутри
    обработчика очищает только ``__cause__``, а ``__context__`` сохраняет
    исходное исключение с секретом (D-02 security-I3-T7).
    """
    return VectorStoreUnavailableError(
        f"vector store is unavailable: {operation} failed"
    )


def _call(operation: str, call: Callable[[], _T]) -> _T:
    """Выполняет RPC, превращая ошибки транспорта в ``VectorStoreUnavailableError``.

    ``raise`` намеренно стоит **после** ``try/except``: к этому моменту
    Python уже вышел из обработчика и снял текущее исключение, поэтому у
    результата ``__context__ is None``. Вариант ``raise _unavailable(...)
    from None`` внутри ``except`` оставлял бы исходный ``ResponseHandlingException``
    (с URL и ``api_key``) в ``__context__`` — его прочитает любой
    сериализатор цепочки, игнорирующий ``__suppress_context__`` (D-02).

    Args:
        operation: имя операции для диагностики (без URL/секретов).
        call: сама RPC-операция (closure над клиентом).

    Returns:
        Результат ``call`` без изменений.

    Raises:
        VectorStoreUnavailableError: транспорт/сервер недоступен. Текст
            содержит только имя операции; причина не цепляется ни как
            ``__cause__``, ни как ``__context__``.
    """
    error: VectorStoreUnavailableError | None = None
    try:
        return call()
    except _TRANSPORT_ERRORS:
        # Только факт сбоя: str(исходного) может содержать URL/api_key.
        error = _unavailable(operation)
    raise error


def _all_finite(values: Sequence[float]) -> bool:
    """Все компоненты конечны (``math.isfinite``); ``nan``/``inf`` → False."""
    return all(math.isfinite(value) for value in values)


def _settings_dimension(settings: Any) -> int:
    """``EMBEDDING_DIM`` как положительное целое (``ConfigurationError``)."""
    raw = getattr(settings, "EMBEDDING_DIM", None)
    try:
        dimension = int(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(
            f"EMBEDDING_DIM must be an integer; got {raw!r}"
        ) from exc
    if dimension <= 0:
        raise ConfigurationError(
            f"EMBEDDING_DIM must be greater than 0; got {dimension}"
        )
    return dimension


def _coerce_dense(vector: Sequence[float], dimension: int, *, role: str) -> List[float]:
    """Копия dense-вектора + проверка размерности и конечности (R-2).

    Raises:
        ConfigurationError: размерность не совпадает или есть ``nan``/``inf``.
    """
    values = [float(value) for value in vector]
    if len(values) != dimension:
        raise ConfigurationError(
            f"{role} vector dimension mismatch: expected {dimension}, "
            f"got {len(values)}"
        )
    if not _all_finite(values):
        raise ConfigurationError(
            f"{role} vector contains non-finite components (nan/inf)"
        )
    return values


def _coerce_sparse(
    sparse: SparseVector,
    *,
    role: str,
) -> Tuple[List[int], List[float]]:
    """Индексы/веса sparse-вектора: согласованность и конечность (R-2).

    Raises:
        ConfigurationError: ``len(indices) != len(values)`` или нефинитный вес.
    """
    if len(sparse.indices) != len(sparse.values):
        raise ConfigurationError(
            f"{role} sparse vector is malformed: "
            f"{len(sparse.indices)} indices vs {len(sparse.values)} values"
        )
    indices = [int(index) for index in sparse.indices]
    values = [float(value) for value in sparse.values]
    if not _all_finite(values):
        raise ConfigurationError(
            f"{role} sparse vector contains non-finite components (nan/inf)"
        )
    return indices, values


def _to_filter(filters: RetrievalFilters) -> "models.Filter":
    """Payload-фильтр Qdrant: три обязательных ``must`` и опциональные (R-3).

    Скоуп обязателен и проверяется здесь же (defense in depth): функция может
    вызываться и напрямую, а фильтр без ``tenant_id``/``space_id`` не имеет
    права читать данные. Входной ``RetrievalFilters`` не мутируется — frozen
    dataclass только читается.

    Raises:
        ConfigurationError: неполный скоуп (``session_id``/``tenant_id``/
            ``space_id`` пусты или не строки).
    """
    check_filters(filters)
    conditions: List["models.Condition"] = [
        models.FieldCondition(key=name, match=models.MatchValue(value=getattr(filters, name)))
        for name in SCOPE_FIELDS
    ]
    if filters.document_id is not None:
        conditions.append(
            models.FieldCondition(
                key="document_id",
                match=models.MatchValue(value=filters.document_id),
            )
        )
    if filters.document_version is not None:
        conditions.append(
            models.FieldCondition(
                key="document_version",
                match=models.MatchValue(value=filters.document_version),
            )
        )
    if filters.block_types:
        # ``MatchAny(any=[])`` — невалидный запрос: пустой кортеж не добавляем.
        conditions.append(
            models.FieldCondition(
                key="block_type",
                match=models.MatchAny(any=list(filters.block_types)),
            )
        )
    return models.Filter(must=conditions)


def _chunk_id(payload: Dict[str, Any], point_id: Any) -> str:
    """Ключ выдачи: ``payload["chunk_id"]``, фолбэк — id точки (L-04)."""
    value = payload.get("chunk_id")
    return str(value) if value is not None else str(point_id)


def _dedupe(
    scored: Iterable[Any],
    limit: int,
) -> List[Tuple[str, float, Dict[str, Any]]]:
    """Первое (лучшее) вхождение каждого ``chunk_id`` + срез до ``limit``.

    Qdrant уже отсортировал по убыванию скора, поэтому «первое» = «лучшее».
    Payload копируется: мутация хита вызывающим не меняет хранилище (REQ-22).
    """
    if limit <= 0:  # pragma: no cover - вызывающие отсекают top_k/prefetch <= 0
        return []
    seen: set[str] = set()
    result: List[Tuple[str, float, Dict[str, Any]]] = []
    for point in scored:
        payload = copy.deepcopy(dict(point.payload or {}))
        chunk_id = _chunk_id(payload, point.id)
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        result.append((chunk_id, float(point.score), payload))
        if len(result) >= limit:
            break
    return result


def create_client(settings: Any) -> "QdrantClient":
    """Создаёт клиент Qdrant по ``QDRANT_MODE`` (``local``/``server``).

    Args:
        settings: объект с ``QDRANT_MODE``, ``QDRANT_LOCAL_PATH``, ``QDRANT_URL``,
            ``QDRANT_API_KEY`` (``SecretStr`` или строка), ``QDRANT_TIMEOUT_S``.

    Returns:
        ``QdrantClient``: ``local`` — ``path=QDRANT_LOCAL_PATH or ":memory:"``
        (Docker и сеть не нужны), ``server`` — REST без gRPC.

    Raises:
        ConfigurationError: неизвестный ``QDRANT_MODE`` (без fallback, REQ-10).
            Текст содержит только значение переменной, не URL/ключ.
    """
    mode = str(getattr(settings, "QDRANT_MODE", "server"))
    if mode == "local":
        path = str(getattr(settings, "QDRANT_LOCAL_PATH", "") or ":memory:")
        return QdrantClient(path=path)
    if mode == "server":
        api_key = getattr(settings, "QDRANT_API_KEY", None)
        # SecretStr не попадает в repr; в клиент уходит только значение.
        secret = (
            api_key.get_secret_value()
            if hasattr(api_key, "get_secret_value")
            else api_key
        )
        return QdrantClient(
            url=str(getattr(settings, "QDRANT_URL", "http://localhost:6333")),
            api_key=secret or None,
            timeout=getattr(settings, "QDRANT_TIMEOUT_S", 10.0),
            prefer_grpc=False,
        )
    raise ConfigurationError(
        f"unknown QDRANT_MODE {mode!r}; expected one of: local, server"
    )


class QdrantVectorStore(VectorStore):
    """Порт ``VectorStore`` на Qdrant: named dense + sparse, клиентский RRF.

    ``client`` и ``collection`` инъектируются для тестов (local mode,
    spy-клиент): в проде их создаёт фабрика из ``Settings``. Схема коллекции
    фиксируется при первом обращении так же, как в ``InMemoryVectorStore``:
    смена ``EMBEDDING_DIM`` в том же объекте настроек даёт
    ``ConfigurationError`` (рассинхрон с уже созданной коллекцией).

    ``upsert`` строже памяти: нефинитные компоненты dense/sparse →
    ``ConfigurationError``. Qdrant не умеет хранить ``nan``/``inf``
    осмысленно: точка «пропадает» из выдачи или ломает скоры соседей, поэтому
    такой батч отвергается целиком **до** записи (в памяти точка остаётся,
    но не участвует в ранжировании — L-01).
    """

    def __init__(
        self,
        settings: Any,
        *,
        client: "QdrantClient | None" = None,
        collection: str | None = None,
    ) -> None:
        self._settings = settings
        self._collection = str(
            collection
            or getattr(settings, "QDRANT_COLLECTION", "rag_dev")
        )
        self._sparse_idf = bool(getattr(settings, "QDRANT_SPARSE_IDF", False))
        self._client = client if client is not None else create_client(settings)
        self._spec: CollectionSpec | None = None

    # ------------------------------------------------------------------ #
    # Внутреннее: схема, клиент, фильтры
    # ------------------------------------------------------------------ #
    def _fix_dimension(self) -> CollectionSpec:
        """Инициализирует (или сверяет) спецификацию коллекции.

        Raises:
            ConfigurationError: ``EMBEDDING_DIM`` изменился после фиксации.
        """
        dimension = _settings_dimension(self._settings)
        if self._spec is None:
            self._spec = collection_spec(dimension, sparse_idf=self._sparse_idf)
            return self._spec
        if self._spec.dimension != dimension:
            raise ConfigurationError(
                "collection is already initialized with dimension "
                f"{self._spec.dimension}; EMBEDDING_DIM={dimension} requires "
                "recreating the collection (drop the index and re-embed)"
            )
        return self._spec

    @property
    def dimension(self) -> int:
        """Зафиксированная размерность dense-вектора."""
        return self._fix_dimension().dimension

    def _require_collection(self) -> str:
        """Возвращает имя коллекции или ``VectorStoreUnavailableError``.

        Отсутствие коллекции — не падение и не пустая выдача: это
        недоступное хранилище (диагностика ``collection is not created``),
        иначе поиск «молча» отвечал бы пустым результатом на неверный ENV.
        """
        exists = _call(
            "collection_exists",
            lambda: self._client.collection_exists(self._collection),
        )
        if not exists:
            raise VectorStoreUnavailableError(
                f"{_NO_COLLECTION}: {self._collection}"
            )
        return self._collection

    def _count(self, filters: RetrievalFilters) -> int:
        """``count(exact=True)`` по фильтру (транспортные ошибки маппятся)."""
        query_filter = _to_filter(filters)
        result = _call(
            "count",
            lambda: self._client.count(
                self._collection,
                count_filter=query_filter,
                exact=True,
            ),
        )
        return int(result.count)

    # ------------------------------------------------------------------ #
    # Порт VectorStore
    # ------------------------------------------------------------------ #
    def ensure_collection(self) -> None:
        """Идемпотентно создаёт/проверяет коллекцию и payload-индексы (F-2).

        Вызывается **только** из ``api/composition.get_services()``. При
        существующей коллекции проверяются размерность dense и наличие
        sparse-вектора: рассинхрон ENV с индексом — ``ConfigurationError``,
        а не тихая запись «не той» размерности.

        Raises:
            ConfigurationError: ``EMBEDDING_DIM`` не совпал с ``size`` уже
                созданной коллекции или в ней нет named sparse-вектора.
            VectorStoreUnavailableError: транспорт/сервер недоступен.
        """
        spec = self._fix_dimension()
        exists = _call(
            "collection_exists",
            lambda: self._client.collection_exists(self._collection),
        )
        if exists:
            self._verify_schema(spec)
            return
        _call("create_collection", lambda: self._create_collection(spec))
        for field, schema_name in PAYLOAD_INDEXES.items():
            _call(
                "create_payload_index",
                lambda field=field, schema_name=schema_name: (
                    self._client.create_payload_index(
                        self._collection,
                        field_name=field,
                        field_schema=_PAYLOAD_SCHEMAS[schema_name],
                        wait=True,
                    )
                ),
            )

    def _create_collection(self, spec: CollectionSpec) -> None:
        """``create_collection`` с named dense + sparse (A.1/A.2)."""
        self._client.create_collection(
            collection_name=self._collection,
            vectors_config={
                spec.dense_vector_name: models.VectorParams(
                    size=spec.dimension,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                spec.sparse_vector_name: models.SparseVectorParams(
                    modifier=models.Modifier.IDF if spec.sparse_idf else None
                )
            },
        )

    def _verify_schema(self, spec: CollectionSpec) -> None:
        """Сверяет существующую коллекцию с ENV (размерность, sparse).

        Raises:
            ConfigurationError: размерность dense не совпала или sparse-вектора
                нет. Сообщение содержит только числа/имена векторов.
        """
        info = _call(
            "get_collection",
            lambda: self._client.get_collection(self._collection),
        )
        params = info.config.params
        vectors = params.vectors
        dense = vectors.get(spec.dense_vector_name) if isinstance(vectors, dict) else None
        if dense is None or int(getattr(dense, "size", 0)) != spec.dimension:
            actual = getattr(dense, "size", None)
            raise ConfigurationError(
                f"collection {self._collection!r} has dense size {actual}, "
                f"EMBEDDING_DIM={spec.dimension} requires recreating the "
                "collection (drop the index and re-embed)"
            )
        sparse = params.sparse_vectors or {}
        if spec.sparse_vector_name not in sparse:
            raise ConfigurationError(
                f"collection {self._collection!r} has no "
                f"{spec.sparse_vector_name!r} sparse vector; recreate the "
                "collection"
            )

    def upsert(self, points: Sequence[VectorPoint]) -> int:
        """Вставляет/обновляет точки; возвращает число **уникальных** id.

        Валидация и дедупликация — **до** записи: сначала весь вход проверяется
        (payload A.3, размерность, конечность), затем id схлопываются
        (последний побеждает), и только потом точки уходят в Qdrant пачками
        по :data:`UPSERT_BATCH_SIZE` (AC-8: payload точки ≈33 КБ, 10 000
        чанков в одном запросе — ~330 МБ против серверного лимита ~32 МБ).
        Payload глубоко копируется: мутация словаря вызывающим хранилище не
        меняет (REQ-22).

        ``wait=True`` — на **каждой** пачке, а не только на последней: так
        ошибка привязывается к конкретной пачке (а не «плавает» в фоновой
        очереди), а следующая пачка гарантированно не обгоняет предыдущую.
        Плата — один лишний round-trip на 64 точки, что несопоставимо с ценой
        самой записи.

        **Частичная запись возможна:** пачки до сбойной уже закоммичены, и
        ``VectorStoreUnavailableError`` не откатывает их. Это безопасно:
        ``point.id`` детерминирован (``uuid5`` от скоупа и чанка), поэтому
        повторный ``upsert`` того же документа перезаписывает те же точки
        (REQ-8), а ``IndexDocumentService`` перед записью делает ``delete``
        по ``document_id``.

        Raises:
            ConfigurationError: нет обязательных ключей payload A.3
                (``chunk_id``/``document_id``/``session_id``/``sequence``/
                ``text``), размерность dense не совпала со схемой,
                ``len(indices) != len(values)`` или компонент нефинитен
                (**строже памяти**: Qdrant не хранит ``nan``/``inf``).
                При любой ошибке валидации ни одна точка не записывается.
            VectorStoreUnavailableError: коллекция не создана или транспорт
                недоступен (пачки до сбойной могли сохраниться).
        """
        spec = self._fix_dimension()
        prepared: Dict[str, "models.PointStruct"] = {}
        for point in points:
            payload = copy.deepcopy(dict(point.payload))
            check_payload(payload)
            dense = _coerce_dense(point.dense, spec.dimension, role="dense")
            indices, values = _coerce_sparse(point.sparse, role="point")
            # Ключ — UUID-форма id: дедупликация по всему батчу (в т.ч. между
            # пачками), последнее вхождение побеждает.
            prepared[str(point.id)] = models.PointStruct(
                id=str(point.id),
                vector={
                    DENSE_VECTOR_NAME: dense,
                    SPARSE_VECTOR_NAME: models.SparseVector(
                        indices=indices, values=values
                    ),
                },
                payload=payload,
            )
        if not prepared:
            return 0
        collection = self._require_collection()
        batch = list(prepared.values())
        for start in range(0, len(batch), UPSERT_BATCH_SIZE):
            chunk = batch[start : start + UPSERT_BATCH_SIZE]
            _call(
                "upsert",
                lambda chunk=chunk: self._client.upsert(
                    collection, points=chunk, wait=True
                ),
            )
        return len(prepared)

    def delete(self, filters: RetrievalFilters) -> int:
        """Удаляет точки по фильтрам и возвращает **точное** число удалённых.

        Qdrant не возвращает количество удалённых точек (RESEARCH 02 §A.8),
        поэтому ``count(exact=True)`` выполняется до ``delete``.

        Raises:
            ConfigurationError: неполный скоуп фильтров (R-1).
            VectorStoreUnavailableError: коллекция не создана или транспорт.
        """
        check_filters(filters)
        collection = self._require_collection()
        removed = self._count(filters)
        query_filter = _to_filter(filters)
        _call(
            "delete",
            lambda: self._client.delete(
                collection,
                points_selector=models.FilterSelector(filter=query_filter),
                wait=True,
            ),
        )
        return removed

    def search(
        self,
        vector: Sequence[float],
        filters: RetrievalFilters,
        top_k: int,
    ) -> List[SearchHit]:
        """Dense-поиск top-k; порядок — как вернул Qdrant (score desc).

        Скоуп фильтра проверяется **первой строкой** (R-1), нефинитный
        запрос отвергается до RPC (R-2). Выдача дедуплицируется по
        ``payload["chunk_id"]`` (L-04): две точки с разными id, но одинаковым
        ``chunk_id`` дают один хит.

        Raises:
            ConfigurationError: неполный скоуп, неверная размерность или
                ``nan``/``inf`` в запросе.
            VectorStoreUnavailableError: коллекция не создана или транспорт.
        """
        check_filters(filters)
        query = _coerce_dense(vector, self._fix_dimension().dimension, role="query")
        if top_k <= 0:
            return []
        collection = self._require_collection()
        query_filter = _to_filter(filters)
        response = _call(
            "search",
            lambda: self._client.query_points(
                collection,
                query=query,
                using=DENSE_VECTOR_NAME,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            ),
        )
        return [
            SearchHit(
                chunk_id=chunk_id,
                score=score,
                payload=payload,
                dense_score=score,
            )
            for chunk_id, score, payload in _dedupe(response.points, top_k)
        ]

    def search_hybrid(
        self,
        dense: Sequence[float],
        sparse: SparseVector,
        filters: RetrievalFilters,
        top_k: int,
        prefetch: int = 50,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> List[SearchHit]:
        """Dense top-prefetch + sparse top-prefetch, слитые клиентским RRF.

        Два отдельных ``query_points`` (RESEARCH 02 §A.3): нативная фузия
        Qdrant не отдаёт ``dense_score``/``sparse_score``. Обе ветки
        дедуплицируются по ``chunk_id`` до слияния, payload берётся из
        candidate-map. Пустой sparse-запрос (``indices == []``) → только
        dense-ветка: ``SparseVector`` без термов невалиден для Qdrant.

        Raises:
            ConfigurationError: неполный скоуп, неверная размерность,
                ``nan``/``inf`` в dense/sparse или ``rrf_k <= 0``
                (проверка ``rrf_k`` — **до** любого RPC, D-01).
            VectorStoreUnavailableError: коллекция не создана или транспорт.
        """
        check_filters(filters)
        dense_query = _coerce_dense(
            dense, self._fix_dimension().dimension, role="query"
        )
        indices, values = _coerce_sparse(sparse, role="query")
        if top_k <= 0 or prefetch <= 0:
            return []
        # D-01: невалидный ``rrf_k`` — конфигурационная ошибка, а не сетевой
        # отказ. Проверка стоит до RPC (collection_exists/query_points), иначе
        # при недоступном сервере вызывающий получил бы
        # ``VectorStoreUnavailableError`` вместо ``ConfigurationError``.
        check_rrf_k(rrf_k)
        collection = self._require_collection()
        query_filter = _to_filter(filters)

        def _queries() -> Tuple[List[Any], List[Any]]:
            dense_response = self._client.query_points(
                collection,
                query=dense_query,
                using=DENSE_VECTOR_NAME,
                query_filter=query_filter,
                limit=prefetch,
                with_payload=True,
            )
            sparse_response = (
                self._client.query_points(
                    collection,
                    query=models.SparseVector(indices=indices, values=values),
                    using=SPARSE_VECTOR_NAME,
                    query_filter=query_filter,
                    limit=prefetch,
                    with_payload=True,
                )
                if indices
                else None
            )
            return dense_response.points, (
                sparse_response.points if sparse_response is not None else []
            )

        dense_points, sparse_points = _call("search_hybrid", _queries)

        dense_ranked = _dedupe(dense_points, prefetch)
        sparse_ranked = _dedupe(sparse_points, prefetch)
        candidates: Dict[str, Dict[str, Any]] = {}
        for chunk_id, _score, payload in dense_ranked + sparse_ranked:
            candidates.setdefault(chunk_id, payload)

        fused = fuse_rrf(
            [(chunk_id, score) for chunk_id, score, _payload in dense_ranked],
            [(chunk_id, score) for chunk_id, score, _payload in sparse_ranked],
            top_k=top_k,
            rrf_k=rrf_k,
        )
        return [
            SearchHit(
                chunk_id=chunk_id,
                score=rrf_score,
                payload=copy.deepcopy(candidates.get(chunk_id, {})),
                dense_score=dense_score,
                sparse_score=sparse_score,
                rrf_score=rrf_score,
            )
            for chunk_id, rrf_score, dense_score, sparse_score in fused
        ]

    def stats(self, filters: RetrievalFilters) -> IndexStats:
        """Сводка по отфильтрованной части коллекции.

        Raises:
            ConfigurationError: неполный скоуп фильтров (R-1).
            VectorStoreUnavailableError: коллекция не создана или транспорт.
        """
        check_filters(filters)
        spec = self._fix_dimension()
        self._require_collection()
        return IndexStats(
            collection=self._collection,
            points=self._count(filters),
            dimension=spec.dimension,
            sparse=True,
            distance=DISTANCE,
        )
