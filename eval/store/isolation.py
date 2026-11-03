"""Снимки изоляции eval-прогона: точные счётчики коллекций (AC-8).

Изоляция доказывается **сравнением** ``count(exact=True)`` всех коллекций
Qdrant до и после прогона: ``rag_dev`` и чужие коллекции не должны меняться,
а все точки прогона обязаны лежать только в ``rag_eval_<config_hash>``.
Модуль только читает (``get_collections``/``collection_exists``/``count``) и
ничего не создаёт и не удаляет.

Импорт ``qdrant_client`` сюда не попадает: используется клиент вызывающего,
поэтому модуль безопасно импортировать из харнесса.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

from eval.store.client import is_local_client, qdrant_call
from rag_parser.core.errors import VectorStoreUnavailableError

__all__ = [
    "RAG_DEV_COLLECTION",
    "collection_counts",
    "collection_point_count",
    "rag_dev_count",
]

#: Прод-коллекция, которую eval-прогон не имеет права менять.
RAG_DEV_COLLECTION: Final[str] = "rag_dev"


def collection_point_count(client: Any, name: str) -> int | None:
    """``count(exact=True)`` коллекции или ``None``, если её нет.

    Args:
        client: клиент Qdrant (server или ``:memory:``).
        name: имя коллекции (может быть любым: функция только читает).

    Returns:
        Точное число точек либо ``None`` при отсутствии коллекции.

    Raises:
        VectorStoreUnavailableError: Qdrant недоступен.
    """
    local = is_local_client(client)
    exists = qdrant_call(
        "collection_exists",
        lambda: client.collection_exists(name),
        local=local,
    )
    if not exists:
        return None
    counted = qdrant_call(
        "count",
        lambda: client.count(collection_name=name, exact=True),
        local=local,
    )
    return int(counted.count)


def rag_dev_count(client: Any) -> int | None:
    """Точное число точек ``rag_dev`` или ``None`` (коллекции нет)."""
    return collection_point_count(client, RAG_DEV_COLLECTION)


def collection_counts(
    client: Any,
    *,
    names: Sequence[str] | None = None,
) -> dict[str, int]:
    """Снимок ``name → count(exact=True)`` по коллекциям Qdrant.

    Коллекции, исчезнувшие между ``get_collections`` и ``count`` (гонка с
    другим процессом), пропускаются: снимок не должен падать из-за чужой
    мутации. ``names`` ограничивает набор (например, только ``rag_dev``).

    Args:
        client: клиент Qdrant.
        names: имена для снимка; ``None`` — все коллекции.

    Returns:
        Новый отсортированный по имени словарь; входной ``names`` не
        мутируется (AGENTS.md п.7).
    """
    local = is_local_client(client)
    listing = qdrant_call(
        "get_collections",
        lambda: client.get_collections(),
        local=local,
    )
    available = sorted(item.name for item in listing.collections)
    wanted = None if names is None else {str(item) for item in names}
    snapshot: dict[str, int] = {}
    for name in available:
        if wanted is not None and name not in wanted:
            continue
        try:
            counted = qdrant_call(
                "count",
                lambda name=name: client.count(
                    collection_name=name, exact=True
                ),
                local=local,
            )
        except VectorStoreUnavailableError:
            # Коллекция исчезла/недоступна между listing и count — не
            # выдумываем ноль, просто не включаем её в снимок.
            continue
        snapshot[name] = int(counted.count)
    return snapshot
