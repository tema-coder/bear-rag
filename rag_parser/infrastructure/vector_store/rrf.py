"""Клиентская фузия Reciprocal Rank Fusion (A.5 ТЗ, ADR-002).

Единственная реализация RRF в коде: её используют и ``InMemoryVectorStore``,
и ``QdrantVectorStore`` (I3-T2). Qdrant при нативной фузии
(``prefetch`` + ``FusionQuery``) не возвращает ``dense_score``/``sparse_score``,
а они нужны UI, поэтому два запроса выполняются раздельно, а слияние делается
здесь.

Формула A.5::

    score(d) = Σ_i 1 / (k + rank_i(d)),   rank с 1, k = RRF_K (60)

Модуль зависит только от stdlib (``core.errors`` — тоже stdlib), поэтому
импортируется без ``torch``/``numpy``/``qdrant_client`` (TECH-9, REQ-24).
"""

from __future__ import annotations

from typing import Final, Sequence

from rag_parser.core.errors import ConfigurationError

__all__ = ["DEFAULT_RRF_K", "check_rrf_k", "fuse_rrf"]

#: Совпадает с ``Settings.RRF_K`` (ENV ``RRF_K``, по умолчанию 60).
#: Дублируется литералом, чтобы модуль не тянул ``core.config`` (pydantic).
DEFAULT_RRF_K: Final[int] = 60


def check_rrf_k(rrf_k: int) -> None:
    """Проверяет константу сглаживания ``k`` до любого чтения/слияния.

    Единственная реализация правила: её вызывают и :func:`fuse_rrf`, и
    ``QdrantVectorStore.search_hybrid``. Адаптеру проверка нужна **до** RPC:
    иначе невалидный ``RRF_K`` из ENV выяснялся бы после двух запросов к
    Qdrant (или подменялся ``VectorStoreUnavailableError`` при недоступном
    сервере, то есть ошибка конфигурации маскировалась бы сетевой).

    Raises:
        ConfigurationError: ``rrf_k <= 0`` (деление на ноль / бессмысленный
            скор). Сообщение содержит только число.
    """
    if rrf_k <= 0:
        raise ConfigurationError(f"rrf_k must be greater than 0; got {rrf_k}")


def _rank_branch(
    hits: Sequence[tuple[str, float]],
    rrf_k: int,
    contributions: dict[str, float],
    branch_scores: dict[str, float],
) -> None:
    """Добавляет вклад одной ветки; первый (лучший) ранг id побеждает."""
    seen: set[str] = set()
    for rank, (chunk_id, score) in enumerate(hits, start=1):
        if chunk_id in seen:
            # Дубликат id в ветке — аномалия: ранг уже занят лучшим вхождением.
            continue
        seen.add(chunk_id)
        contributions[chunk_id] = contributions.get(chunk_id, 0.0) + 1.0 / (
            rrf_k + rank
        )
        branch_scores[chunk_id] = float(score)


def fuse_rrf(
    dense_hits: Sequence[tuple[str, float]],
    sparse_hits: Sequence[tuple[str, float]],
    top_k: int,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[tuple[str, float, float, float]]:
    """Сливает две ранжированные ветки по RRF.

    Args:
        dense_hits: ``(chunk_id, score)`` в порядке убывания dense-скора;
            ранг = позиция в последовательности (с 1).
        sparse_hits: то же для sparse-ветки.
        top_k: максимум хитов в результате; ``<= 0`` → пустой список.
        rrf_k: константа сглаживания ``k`` (ENV ``RRF_K``).

    Returns:
        ``[(chunk_id, rrf_score, dense_score, sparse_score), ...]``,
        отсортировано по убыванию ``rrf_score``, при равенстве — по
        возрастанию ``chunk_id`` (детерминизм при повторах). Для хита,
        найденного только в одной ветке, скор отсутствующей ветки — ``0.0``.

    Raises:
        ConfigurationError: ``rrf_k <= 0`` (деление на ноль / бессмысленный скор).
    """
    check_rrf_k(rrf_k)
    if top_k <= 0:
        return []

    contributions: dict[str, float] = {}
    branch_scores: dict[str, float] = {}
    # Порядок обхода фиксирован: сначала dense, затем sparse — сумма
    # накапливается в одном и том же порядке, результат воспроизводим.
    _rank_branch(dense_hits, rrf_k, contributions, branch_scores)
    _rank_branch(sparse_hits, rrf_k, contributions, branch_scores)

    dense_scores = {chunk_id: score for chunk_id, score in dense_hits}
    sparse_scores = {chunk_id: score for chunk_id, score in sparse_hits}

    fused = [
        (
            chunk_id,
            rrf_score,
            dense_scores.get(chunk_id, 0.0),
            sparse_scores.get(chunk_id, 0.0),
        )
        for chunk_id, rrf_score in contributions.items()
    ]
    fused.sort(key=lambda item: (-item[1], item[0]))
    return fused[:top_k]
