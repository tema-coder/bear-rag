"""Схема коллекции векторного хранилища как stdlib-данные.

Модуль намеренно **не** импортирует ``qdrant_client`` (TECH-9, REQ-24):
в офлайн-итерации I3-T1 клиент не установлен, а схема нужна и тестам, и
фабрике I3-T2, которая переведёт эти данные в ``models.VectorParams`` /
``models.SparseVectorParams`` / ``models.PayloadSchemaType``.

Источник значений — Приложение A.2/A.3/A.4 ТЗ ``embedding-qdrant-mvp``
и ``docs/research/02-qdrant-chonkie.md`` §A.1, §A.2:

* два named-вектора: ``dense`` (Cosine, размерность ``EMBEDDING_DIM``) и
  ``sparse`` (dot product, опционально ``modifier=IDF``);
* payload-индексы — keyword для идентификаторов и ``block_type``,
  integer для ``sequence``/``document_version``.

Значения из ENV (размерность, ``QDRANT_SPARSE_IDF``) передаёт вызывающий:
схема не читает ``Settings`` и не зависит от ``pydantic``.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Mapping

from rag_parser.core.errors import ConfigurationError

__all__ = [
    "DENSE_VECTOR_NAME",
    "DISTANCE",
    "INDEXED_PAYLOAD_KEYS",
    "PAYLOAD_INDEXES",
    "PAYLOAD_KEYS",
    "PAYLOAD_SCHEMA_TYPES",
    "REQUIRED_PAYLOAD_KEYS",
    "SPARSE_VECTOR_NAME",
    "CollectionSpec",
    "collection_spec",
    "missing_required_keys",
]

# --- Имена named-векторов (A.4) ---------------------------------------------
DENSE_VECTOR_NAME: Final[str] = "dense"
SPARSE_VECTOR_NAME: Final[str] = "sparse"

#: Метрика dense-векторов: ``models.Distance.COSINE`` в I3-T2.
DISTANCE: Final[str] = "Cosine"

#: Допустимые схемы payload-индексов (``models.PayloadSchemaType``, §A.2).
PAYLOAD_SCHEMA_TYPES: Final[frozenset[str]] = frozenset({"keyword", "integer"})

#: Payload-индексы (§A.2). Неизменяемое отображение: ``MappingProxyType``
#: отвечает ``TypeError`` на запись, а не молча меняется.
PAYLOAD_INDEXES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "session_id": "keyword",
        "tenant_id": "keyword",
        "space_id": "keyword",
        "document_id": "keyword",
        "parent_id": "keyword",
        "block_type": "keyword",
        "sequence": "integer",
        "document_version": "integer",
    }
)

#: Полный набор ключей payload точки (A.3 ТЗ). Используется для валидации
#: маппера чанка в точку и для контрактных тестов.
PAYLOAD_KEYS: Final[frozenset[str]] = frozenset(
    {
        "chunk_id",
        "document_id",
        "document_version",
        "sequence",
        "session_id",
        "tenant_id",
        "space_id",
        "block_type",
        "parent_id",
        "breadcrumb",
        "chunk_order",
        "token_count",
        "mime_type",
        "filename",
        "text",
        "text_for_embedding",
    }
)

#: Ключи, по которым реально строятся индексы Qdrant (§A.2).
INDEXED_PAYLOAD_KEYS: Final[frozenset[str]] = frozenset(PAYLOAD_INDEXES)

#: Минимум, без которого точка невалидна: без этих полей поиск и удаление
#: по фильтрам не имеют смысла (``session_id`` — обязательный скоуп).
REQUIRED_PAYLOAD_KEYS: Final[frozenset[str]] = frozenset(
    {"chunk_id", "document_id", "session_id", "sequence", "text"}
)


@dataclass(frozen=True)
class CollectionSpec:
    """Описание коллекции, переносимое в ``qdrant_client.models`` (I3-T2).

    ``sparse_idf`` — значение ENV ``QDRANT_SPARSE_IDF``: при ``True`` фабрика
    I3-T2 выставит ``models.Modifier.IDF`` на sparse-вектор (сервер ≥ 1.10).
    """

    dimension: int
    distance: str
    dense_vector_name: str
    sparse_vector_name: str
    sparse_idf: bool


def collection_spec(dimension: int, *, sparse_idf: bool = False) -> CollectionSpec:
    """Собирает иммутабельную спецификацию коллекции.

    Args:
        dimension: размерность dense-вектора (``EMBEDDING_DIM``).
        sparse_idf: включён ли ``modifier=IDF`` для sparse (``QDRANT_SPARSE_IDF``).

    Raises:
        ConfigurationError: размерность не положительная или не целая.
    """
    try:
        size = int(dimension)
    except (TypeError, ValueError) as exc:  # bool тоже приведётся, это ок
        raise ConfigurationError(
            f"collection dimension must be an integer; got {dimension!r}"
        ) from exc
    if size <= 0:
        raise ConfigurationError(
            f"collection dimension must be greater than 0; got {size}"
        )
    return CollectionSpec(
        dimension=size,
        distance=DISTANCE,
        dense_vector_name=DENSE_VECTOR_NAME,
        sparse_vector_name=SPARSE_VECTOR_NAME,
        sparse_idf=bool(sparse_idf),
    )


def missing_required_keys(payload: Mapping[str, object]) -> frozenset[str]:
    """Возвращает отсутствующие обязательные ключи payload (A.3).

    Пустое множество — payload валиден. Функция не бросает исключений и не
    мутирует вход: решение о реакции принимает вызывающий слой (маппер I4/I5).
    """
    return REQUIRED_PAYLOAD_KEYS - frozenset(payload)
