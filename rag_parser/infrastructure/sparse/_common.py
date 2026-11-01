"""Общие инварианты разреженного вектора (REQ-5).

Все провайдеры (``neural_sparse``, ``splade``, ``lexical``, ``stub``) сводят
свой результат к одному контракту:

* ``indices`` — целые ``>= 0``, **строго возрастают** (Qdrant требует
  отсортированные индексы для sparse-вектора);
* ``len(indices) == len(values)``;
* все ``values > 0.0`` (нули отбрасываются, а не хранятся);
* ``len(indices) <= top_terms`` (``SPARSE_TOP_TERMS``).

Модуль зависит только от ``core.ports``: ни ``torch``, ни ``tiktoken``,
ни ``numpy`` здесь не импортируются.
"""

from __future__ import annotations

from typing import Dict, Mapping

from rag_parser.core.ports import SparseVector

__all__ = ["finalize_sparse"]


def finalize_sparse(scores: Mapping[int, float], top_terms: int) -> SparseVector:
    """Приводит «сырые» веса к :class:`SparseVector` с инвариантами REQ-5.

    :param scores: ``{token_id: weight}``; нули и отрицательные веса
        отбрасываются, веса кастуются к ``float``.
    :param top_terms: максимум термов (``SPARSE_TOP_TERMS``); должен быть > 0.
    :raises ValueError: если ``top_terms <= 0`` — это ошибка конфигурации,
        которую нельзя «исправить» молча.
    """
    if top_terms <= 0:
        raise ValueError("top_terms must be greater than 0")

    cleaned: Dict[int, float] = {}
    for index, value in scores.items():
        token_id = int(index)
        weight = float(value)
        # Индексы Qdrant — uint32: отрицательных id в словаре быть не может.
        if token_id < 0 or weight <= 0.0:
            continue
        cleaned[token_id] = weight

    if not cleaned:
        return SparseVector(indices=(), values=())

    # Сначала top-k по весу, затем сортировка по возрастанию индекса:
    # REQ-5 требует возрастающие индексы, а не убывающие веса.
    ranked = sorted(cleaned.items(), key=lambda item: item[1], reverse=True)[:top_terms]
    ranked.sort(key=lambda item: item[0])

    return SparseVector(
        indices=tuple(index for index, _ in ranked),
        values=tuple(weight for _, weight in ranked),
    )
