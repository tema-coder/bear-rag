"""Жизненный цикл изолированной eval-коллекции ``rag_eval_<config_hash>``.

Коллекцию создаёт **харнесс** явным ``create_collection`` (research-05 §2.1):
HNSW ``m=16``/``ef_construct=100`` задаётся на named-векторе ``dense``,
sparse — ``SparseVectorParams()`` без ``modifier`` (IDF off), в ``metadata``
пишется ``config_hash``. Все 8 payload-индексов из
:data:`rag_parser.infrastructure.vector_store.schema.PAYLOAD_INDEXES` создаются
здесь же идемпотентно: ``ensure_collection()`` прод-адаптера на существующей
коллекции индексы **не создаёт** (research-05 §2.2).

Имя коллекции — полный SHA-256 (64 lowercase hex) от ``config_hash``; любая
мутация проходит через :func:`require_eval_name`, поэтому ``rag_dev`` и
неканоничные ``rag_eval_*`` не могут быть удалены даже при ошибке вызывающего
кода (REQ-24, AC-8).

``hnsw_ef`` из ``get_collection()`` не читается (его там нет, research-05
§2.3): в фактических параметрах фиксируется ``hnsw_ef=None`` и
``effective_ef = max(ef_construct, prefetch)``.
"""

from __future__ import annotations

import logging
import re
import warnings
from dataclasses import dataclass
from typing import Any, Final, Mapping

from qdrant_client import models

from eval.config import config_hash
from eval.store.client import is_local_client, qdrant_call
from rag_parser.core.errors import ConfigurationError, VectorStoreUnavailableError
from rag_parser.infrastructure.vector_store.schema import (
    DENSE_VECTOR_NAME,
    PAYLOAD_INDEXES,
    SPARSE_VECTOR_NAME,
)

__all__ = [
    "DEFAULT_PREFETCH",
    "EVAL_COLLECTION_RE",
    "EVAL_PREFIX",
    "EVAL_RUBQ_RE",
    "HNSW_EF_CONSTRUCT",
    "HNSW_M",
    "CollectionActuals",
    "create_eval_collection",
    "delete_eval_collections",
    "ensure_eval_collection",
    "ensure_payload_indexes",
    "eval_collection_name",
    "read_collection_actuals",
    "require_eval_name",
    "rubq_collection_name",
    "verify_eval_collection",
]

logger = logging.getLogger(__name__)

#: HNSW build-time параметры eval-коллекции (REQ-6, TECH-7).
HNSW_M: Final[int] = 16
HNSW_EF_CONSTRUCT: Final[int] = 100

#: Префикс и строгий шаблон имени: ``rag_eval_`` + полный sha256 (64 hex).
EVAL_PREFIX: Final[str] = "rag_eval_"
EVAL_COLLECTION_RE: Final[re.Pattern[str]] = re.compile(r"^rag_eval_[0-9a-f]{64}$")

#: Изолированная коллекция внешнего baseline: ``rag_eval_rubq_<c8>_<s8>``.
#: Второй суффикс — ``subset_sha256[:8]``: без него RuBQ и локальный прогон
#: совпали бы по ``config_hash`` (REQ-12, AC-8, research-08 §7.1).
EVAL_RUBQ_RE: Final[re.Pattern[str]] = re.compile(
    r"^rag_eval_rubq_[0-9a-f]{8}_[0-9a-f]{8}$"
)

#: ``prefetch`` прогона по умолчанию (совпадает с ``EvalConfig.prefetch``).
DEFAULT_PREFETCH: Final[int] = 50


@dataclass(frozen=True, slots=True)
class CollectionActuals:
    """Фактические параметры eval-коллекции (иммутабельный снимок).

    Словари ``metadata``/``payload_indexes`` — копии ответа клиента: входные
    объекты не мутируются (AGENTS.md п.7). ``hnsw_ef`` всегда ``None``:
    search-time параметр не хранится в конфиге коллекции; сервер использует
    ``ef_construct``, эффективное значение — ``max(ef_construct, prefetch)``.
    """

    name: str
    dim: int
    distance: str
    sparse_present: bool
    sparse_modifier: str | None
    hnsw_m: int
    ef_construct: int
    hnsw_ef: None
    effective_ef: int
    config_hash: str | None
    metadata: Mapping[str, Any]
    payload_indexes: Mapping[str, str]
    points_count: int
    status: str
    created_at: str | None
    qdrant_server_version: str | None
    local_mode: bool

    def to_dict(self) -> dict[str, Any]:
        """JSON-совместимое представление (копии словарей, без секретов)."""
        return {
            "name": self.name,
            "dim": self.dim,
            "distance": self.distance,
            "sparse_present": self.sparse_present,
            "sparse_modifier": self.sparse_modifier,
            "hnsw_m": self.hnsw_m,
            "ef_construct": self.ef_construct,
            "hnsw_ef": self.hnsw_ef,
            "effective_ef": self.effective_ef,
            "config_hash": self.config_hash,
            "metadata": dict(self.metadata),
            "payload_indexes": dict(self.payload_indexes),
            "points_count": self.points_count,
            "status": self.status,
            "created_at": self.created_at,
            "qdrant_server_version": self.qdrant_server_version,
            "local_mode": self.local_mode,
        }


def _enum_value(value: Any) -> Any:
    """``str``/enum → примитив (``Distance.COSINE`` → ``"Cosine"``)."""
    return getattr(value, "value", value)


def _is_eval_name(name: object) -> bool:
    """``True`` для одного из двух каноничных шаблонов eval-коллекции."""
    if not isinstance(name, str):
        return False
    return bool(
        EVAL_COLLECTION_RE.fullmatch(name) or EVAL_RUBQ_RE.fullmatch(name)
    )


def rubq_collection_name(config_digest: str, subset_sha256: str) -> str:
    """``rag_eval_rubq_<config_hash[:8]>_<subset_sha256[:8]>`` (research-08 §7.1).

    Args:
        config_digest: полный SHA-256 конфига (REQ-11).
        subset_sha256: канонический хеш подвыборки RuBQ 2.0.

    Raises:
        ConfigurationError: хеши не 64-hex.
    """
    for value, name in (
        (config_digest, "config_hash"),
        (subset_sha256, "subset_sha256"),
    ):
        text = str(value or "").strip().lower()
        if len(text) != 64 or any(char not in "0123456789abcdef" for char in text):
            raise ConfigurationError(f"{name} must be a 64-char hex digest")
    return (
        f"{EVAL_PREFIX}rubq_{str(config_digest)[:8].lower()}_"
        f"{str(subset_sha256)[:8].lower()}"
    )


def eval_collection_name(
    config: Any,
    *,
    chunker: str,
    dataset: str | None = None,
    subset_sha256: str | None = None,
) -> str:
    """Имя eval-коллекции для чанкера (REQ-6, REQ-11, REQ-12).

    ``dataset=None``/``"local"`` — прежнее поведение ``rag_eval_<config_hash>``.
    ``dataset="rubq"`` — ``rag_eval_rubq_<config_hash[:8]>_<subset_sha256[:8]>``
    (изолированная коллекция внешнего baseline).

    Raises:
        ConfigurationError: ``chunker`` пустой/не строка, неизвестный
            ``dataset`` или невалидный ``subset_sha256``.
    """
    if not isinstance(chunker, str) or not chunker:
        raise ConfigurationError("chunker must be a non-empty string")
    digest = config_hash(config, chunker=chunker)
    if dataset is None or dataset == "local":
        return EVAL_PREFIX + digest
    if dataset == "rubq":
        if subset_sha256 is None:
            raise ConfigurationError(
                "dataset='rubq' requires subset_sha256 (64 hex)"
            )
        return rubq_collection_name(digest, subset_sha256)
    raise ConfigurationError(
        f"unknown eval dataset {dataset!r}; expected one of: local, rubq"
    )


def require_eval_name(name: Any) -> str:
    """Проверяет каноничное имя eval-коллекции, иначе ``ConfigurationError``.

    Единая точка правды перед create/delete. Принимаются ровно два шаблона:
    ``rag_eval_<64 hex>`` (локальный корпус E3) и
    ``rag_eval_rubq_<8 hex>_<8 hex>`` (RuBQ 2.0 baseline). Обычный шаблон
    **не ослаблен**: ``rag_eval_backup``, неполные хеши и ``rag_dev``
    отвергаются.
    """
    if not _is_eval_name(name):
        raise ConfigurationError(
            f"refusing to mutate non-eval collection {name!r}"
        )
    return name


def create_eval_collection(
    client: Any,
    name: str,
    *,
    dim: int,
    config_hash: str,
    metadata: Mapping[str, Any] | None = None,
) -> None:
    """Создаёт eval-коллекцию с HNSW 16/100 и sparse без modifier (REQ-6).

    ``create_collection`` не идемпотентен, поэтому существующая коллекция —
    ``ConfigurationError`` (её нужно верифицировать или удалить явно).

    Raises:
        ConfigurationError: неканоничное имя или коллекция уже существует.
        VectorStoreUnavailableError: Qdrant недоступен.
    """
    require_eval_name(name)
    local = is_local_client(client)
    exists = qdrant_call(
        "collection_exists",
        lambda: client.collection_exists(name),
        local=local,
    )
    if exists:
        raise ConfigurationError(
            f"eval collection {name!r} already exists; verify it or delete it first"
        )

    meta: dict[str, Any] = {
        "config_hash": config_hash,
        "hnsw_m": HNSW_M,
        "hnsw_ef_construct": HNSW_EF_CONSTRUCT,
        "sparse_idf": False,
    }
    if metadata:
        meta.update(dict(metadata))

    qdrant_call(
        "create_collection",
        lambda: client.create_collection(
            collection_name=name,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=int(dim),
                    distance=models.Distance.COSINE,
                    hnsw_config=models.HnswConfigDiff(
                        m=HNSW_M,
                        ef_construct=HNSW_EF_CONSTRUCT,
                    ),
                )
            },
            sparse_vectors_config={
                # index не задаём: sparse-индекс Qdrant — inverted-like по
                # умолчанию. modifier не задаём: None = IDF off (TECH-7).
                SPARSE_VECTOR_NAME: models.SparseVectorParams(),
            },
            metadata=meta,
        ),
        local=local,
    )


def ensure_payload_indexes(client: Any, name: str) -> None:
    """Идемпотентно создаёт все 8 payload-индексов (REQ-6, research-05 §2.2).

    ``create_payload_index`` с той же схемой — no-op, поэтому вызов
    повторяется на каждом старте (в т.ч. после падения между create и
    индексами). В local mode Qdrant индексы игнорирует с ``UserWarning``.
    """
    require_eval_name(name)
    local = is_local_client(client)
    for field, schema_name in PAYLOAD_INDEXES.items():
        qdrant_call(
            "create_payload_index",
            lambda field=field, schema_name=schema_name: (
                client.create_payload_index(
                    collection_name=name,
                    field_name=field,
                    field_schema=models.PayloadSchemaType(schema_name),
                    wait=True,
                )
            ),
            local=local,
        )


def read_collection_actuals(
    client: Any,
    name: str,
    *,
    prefetch: int = DEFAULT_PREFETCH,
) -> CollectionActuals:
    """Снимает фактические параметры коллекции (research-05 §2.3).

    HNSW читается из ``params.vectors["dense"].hnsw_config`` с fallback на
    collection-level ``config.hnsw_config``. ``points_count`` — точный
    ``count(exact=True)`` (приблизительный ``info.points_count`` не годится).

    Raises:
        ConfigurationError: неканоничное имя или нет named-вектора ``dense``.
        VectorStoreUnavailableError: Qdrant недоступен/коллекции нет.
    """
    require_eval_name(name)
    local = is_local_client(client)
    info = qdrant_call(
        "get_collection",
        lambda: client.get_collection(name),
        local=local,
    )
    config = info.config
    params = config.params
    vectors = params.vectors
    dense = (
        vectors.get(DENSE_VECTOR_NAME)
        if isinstance(vectors, Mapping)
        else None
    )
    if dense is None:
        raise ConfigurationError(
            f"collection {name!r} has no named vector {DENSE_VECTOR_NAME!r}"
        )

    base_hnsw = config.hnsw_config
    per_vector = getattr(dense, "hnsw_config", None)
    hnsw_m = (
        per_vector.m
        if per_vector is not None and getattr(per_vector, "m", None) is not None
        else base_hnsw.m
    )
    ef_construct = (
        per_vector.ef_construct
        if per_vector is not None
        and getattr(per_vector, "ef_construct", None) is not None
        else base_hnsw.ef_construct
    )
    ef_construct = int(ef_construct)

    sparse = (params.sparse_vectors or {}).get(SPARSE_VECTOR_NAME)
    sparse_modifier: str | None = None
    if sparse is not None and getattr(sparse, "modifier", None) not in (
        None,
        models.Modifier.NONE,
    ):
        sparse_modifier = str(_enum_value(sparse.modifier))

    metadata = dict(config.metadata or {})
    payload_indexes = {
        field: str(_enum_value(item.data_type))
        for field, item in (info.payload_schema or {}).items()
    }
    counted = qdrant_call(
        "count",
        lambda: client.count(collection_name=name, exact=True),
        local=local,
    )
    version = qdrant_call("info", lambda: client.info(), local=local)

    return CollectionActuals(
        name=name,
        dim=int(dense.size),
        distance=str(_enum_value(dense.distance)),
        sparse_present=sparse is not None,
        sparse_modifier=sparse_modifier,
        hnsw_m=int(hnsw_m),
        ef_construct=ef_construct,
        hnsw_ef=None,
        effective_ef=max(ef_construct, int(prefetch)),
        config_hash=metadata.get("config_hash"),
        metadata=metadata,
        payload_indexes=payload_indexes,
        points_count=int(counted.count),
        status=str(_enum_value(info.status)),
        created_at=info.created_at.isoformat() if info.created_at else None,
        qdrant_server_version=str(getattr(version, "version", "") or "") or None,
        local_mode=local,
    )


def verify_eval_collection(
    client: Any,
    name: str,
    *,
    dim: int,
    config_hash: str,
    prefetch: int = DEFAULT_PREFETCH,
) -> CollectionActuals:
    """Сверяет коллекцию с ожидаемым конфигом (REQ-6, TECH-7, research-05 §3).

    Проверяются dim, distance, наличие ``dense``+``sparse``, ``sparse.modifier``,
    HNSW 16/100 (per-vector или collection-level), ``metadata["config_hash"]``
    и все 8 payload-ключей/типов. В local mode проверки HNSW/payload
    **пропускаются** с ``RuntimeWarning``: ``QdrantLocal`` возвращает
    захардкоженные 16/100 и пустой ``payload_schema``, иначе проверка дала бы
    ложный успех (research-05 §2.3).

    Raises:
        ConfigurationError: коллекции нет или есть расхождения.
        VectorStoreUnavailableError: Qdrant недоступен.
    """
    require_eval_name(name)
    local = is_local_client(client)
    exists = qdrant_call(
        "collection_exists",
        lambda: client.collection_exists(name),
        local=local,
    )
    if not exists:
        raise ConfigurationError(
            f"eval collection {name!r} is not created; run 'collection create' first"
        )

    actual = read_collection_actuals(client, name, prefetch=prefetch)
    problems: list[str] = []
    if actual.dim != int(dim):
        problems.append(f"dense size {actual.dim} != {dim}")
    if actual.distance.lower() != "cosine":
        problems.append(f"distance {actual.distance!r} != Cosine")
    if not actual.sparse_present:
        problems.append(f"no {SPARSE_VECTOR_NAME!r} sparse vector")
    if actual.sparse_modifier is not None:
        problems.append(f"sparse modifier {actual.sparse_modifier!r} != None")
    if actual.config_hash != config_hash:
        problems.append("metadata config_hash mismatch")

    if local:
        warnings.warn(
            "local Qdrant mode: HNSW and payload-index checks are skipped; "
            "use server mode to verify REQ-6/TECH-7",
            RuntimeWarning,
            stacklevel=2,
        )
    else:
        if (actual.hnsw_m, actual.ef_construct) != (HNSW_M, HNSW_EF_CONSTRUCT):
            problems.append(
                f"hnsw {actual.hnsw_m}/{actual.ef_construct} != "
                f"{HNSW_M}/{HNSW_EF_CONSTRUCT}"
            )
        expected_indexes = dict(PAYLOAD_INDEXES)
        missing = sorted(set(expected_indexes) - set(actual.payload_indexes))
        if missing:
            problems.append(f"missing payload indexes: {', '.join(missing)}")
        wrong = {
            field: actual.payload_indexes[field]
            for field, schema_name in expected_indexes.items()
            if field in actual.payload_indexes
            and actual.payload_indexes[field] != schema_name
        }
        if wrong:
            details = ", ".join(
                f"{field}={schema_name!r}" for field, schema_name in wrong.items()
            )
            problems.append(f"payload index type mismatch: {details}")

    if problems:
        raise ConfigurationError(
            f"eval collection {name!r} does not match config: "
            + "; ".join(problems)
        )
    return actual


def ensure_eval_collection(
    client: Any,
    name: str,
    *,
    dim: int,
    config_hash: str,
    metadata: Mapping[str, Any] | None = None,
    prefetch: int = DEFAULT_PREFETCH,
) -> CollectionActuals:
    """Создаёт коллекцию при отсутствии и идемпотентно верифицирует её.

    Повторный вызов (warm-старт) не пересоздаёт коллекцию: индексы
    досоздаются идемпотентно, затем выполняется полная проверка конфига.
    """
    require_eval_name(name)
    local = is_local_client(client)
    exists = qdrant_call(
        "collection_exists",
        lambda: client.collection_exists(name),
        local=local,
    )
    if not exists:
        create_eval_collection(
            client,
            name,
            dim=dim,
            config_hash=config_hash,
            metadata=metadata,
        )
    ensure_payload_indexes(client, name)
    return verify_eval_collection(
        client,
        name,
        dim=dim,
        config_hash=config_hash,
        prefetch=prefetch,
    )


def delete_eval_collections(client: Any, *, name: str | None = None) -> list[str]:
    """Удаляет только каноничные eval-коллекции (REQ-24, AC-8).

    Args:
        client: клиент Qdrant.
        name: удалить одну конкретную коллекцию; ``None`` — все каноничные
            ``rag_eval_<64 hex>`` и ``rag_eval_rubq_<8 hex>_<8 hex>``.

    Returns:
        Отсортированный список фактически удалённых имён.

    Raises:
        ConfigurationError: ``name`` не каноничен.
        VectorStoreUnavailableError: Qdrant недоступен или коллекция осталась
            после удаления.

    ``rag_dev`` и ``rag_eval_*`` неполного вида не удаляются: первое не
    проходит regex, второе попадает только в лог (чужой эксперимент).
    """
    if name is not None:
        require_eval_name(name)
    local = is_local_client(client)
    listing = qdrant_call(
        "get_collections",
        lambda: client.get_collections(),
        local=local,
    )
    names = sorted(item.name for item in listing.collections)

    suspicious: list[str] = []
    if name is not None:
        targets = [name] if name in names else []
    else:
        targets = [item for item in names if _is_eval_name(item)]
        suspicious = [
            item
            for item in names
            if item.startswith(EVAL_PREFIX) and not _is_eval_name(item)
        ]
    for suspicious_name in suspicious:
        logger.warning(
            "eval cleanup: refusing to delete non-canonical collection %r",
            suspicious_name,
        )

    deleted: list[str] = []
    for target in targets:
        require_eval_name(target)
        qdrant_call(
            "delete_collection",
            lambda target=target: client.delete_collection(
                collection_name=target
            ),
            local=local,
        )
        still_exists = qdrant_call(
            "collection_exists",
            lambda target=target: client.collection_exists(target),
            local=local,
        )
        if still_exists:
            raise VectorStoreUnavailableError(
                f"collection {target!r} still exists after delete"
            )
        deleted.append(target)
    return deleted
