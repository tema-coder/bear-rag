"""Retrieval-метрики: Recall, Precision, nDCG, MRR (REQ-8, AC-4).

Все функции — **чистые**: вход (хиты, эталон, индекс) только читается,
результат — число или иммутабельный :class:`RetrievalMetrics`. Ни поиска, ни
RRF, ни пересчёта скоров: харнесс передаёт уже ранжированную выдачу
``SearchService`` (RISK-12).

Определения (ТЗ §2 «Определения метрик»):

* релевантность — хит принадлежит эталонной единице ``(document_id,
  parent_id)``; ``parent_id=None`` — документ целиком, поэтому документная
  единица покрывает любой чанк документа (:meth:`GoldUnit.covers`);
* ``Recall@k`` — 1, если в top-k есть хотя бы один релевантный хит;
* ``Precision@k`` — ``relevant / min(k, len(hits))``; пустая выдача — 0.0;
* ``MRR@k`` — ``1/rank`` первого релевантного в top-k, иначе 0.0;
* ``nDCG@k`` — бинарная релевантность, ``DCG = Σ rel_i / log2(i+1)``,
  ``IDCG`` по ``min(k, N_rel)``; ``N_rel`` — число чанков индекса в
  эталонных единицах вопроса, ``IDCG = 0`` → 0.0.

``rank`` хита — 1-based позиция (см. :mod:`eval.metrics.models`), поэтому
дисконт в nDCG и ``1/rank`` в MRR считаются по ``hit.rank``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from math import log2
from types import MappingProxyType
from typing import Final

from eval.errors import EvalDataError
from eval.metrics.models import (
    CorpusIndex,
    GoldQuestion,
    Hit,
    ordered_hits,
    validate_k,
)

__all__ = [
    "MRR_K",
    "MRR_KS",
    "NDCG_KS",
    "RetrievalMetrics",
    "evaluate_retrieval",
    "is_relevant",
    "mrr_at_k",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
]

#: k для nDCG в отчёте (REQ-8: ``nDCG@5/10``).
NDCG_KS: Final[tuple[int, ...]] = (5, 10)

#: k для MRR в отчёте (REQ-8: ``MRR@10``).
MRR_K: Final[int] = 10

#: k для MRR по умолчанию: канонический ``MRR@10`` (срезы ``@20`` — E6-T2).
MRR_KS: Final[tuple[int, ...]] = (MRR_K,)


@dataclass(frozen=True, slots=True)
class RetrievalMetrics:
    """Macro-средние retrieval-метрики слоя 2 (REQ-8).

    ``recall_at``/``precision_at`` — по всем ``ks`` прогона, ``ndcg_at`` — по
    запрошенным ``k`` nDCG, ``mrr_at`` — по запрошенным ``k`` MRR
    (канонически ``mrr@10``). ``by_format``/``by_document`` — те же метрики,
    сгруппированные по внешним меткам вопросов; группы с одним наблюдением
    помечаются в отчёте как направление, а не вывод (ТЗ §3).

    Отображения обёрнуты в ``MappingProxyType`` и не меняются после создания.
    """

    questions: int
    recall_at: Mapping[int, float]
    precision_at: Mapping[int, float]
    ndcg_at: Mapping[int, float]
    mrr_at_10: float
    by_format: Mapping[str, Mapping[str, float]]
    by_document: Mapping[str, Mapping[str, float]]
    #: ``k → MRR``; пустая карта означает «только ``MRR@MRR_K``».
    mrr_at: Mapping[int, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "recall_at",
            MappingProxyType(dict(sorted(self.recall_at.items()))),
        )
        object.__setattr__(
            self,
            "precision_at",
            MappingProxyType(dict(sorted(self.precision_at.items()))),
        )
        object.__setattr__(
            self, "ndcg_at", MappingProxyType(dict(sorted(self.ndcg_at.items())))
        )
        mrr_at = dict(self.mrr_at) or {MRR_K: float(self.mrr_at_10)}
        object.__setattr__(
            self, "mrr_at", MappingProxyType(dict(sorted(mrr_at.items())))
        )
        if MRR_K in mrr_at:
            object.__setattr__(self, "mrr_at_10", float(mrr_at[MRR_K]))
        object.__setattr__(
            self, "by_format", _freeze_groups(self.by_format)
        )
        object.__setattr__(
            self, "by_document", _freeze_groups(self.by_document)
        )

    def flat(self) -> dict[str, float]:
        """Плоский ``dict`` для ``metrics.csv``: ``recall@k``, ``ndcg@k``...

        Ключи стабильны и сортированы: ``mrr@10``, ``ndcg@5``, ...
        """
        result: dict[str, float] = {}
        for k, value in self.recall_at.items():
            result[f"recall@{k}"] = float(value)
        for k, value in self.precision_at.items():
            result[f"precision@{k}"] = float(value)
        for k, value in self.ndcg_at.items():
            result[f"ndcg@{k}"] = float(value)
        for k, value in self.mrr_at.items():
            result[f"mrr@{k}"] = float(value)
        return result


def _freeze_groups(
    groups: Mapping[str, Mapping[str, float]],
) -> Mapping[str, Mapping[str, float]]:
    """Копия разбивки с неизменяемыми вложенными отображениями."""
    frozen: dict[str, Mapping[str, float]] = {}
    for label, values in groups.items():
        frozen[str(label)] = MappingProxyType(
            {str(key): float(value) for key, value in values.items()}
        )
    return MappingProxyType(frozen)


def _require_gold(gold: object) -> GoldQuestion:
    if not isinstance(gold, GoldQuestion):
        raise TypeError(
            f"gold must be GoldQuestion; got {type(gold).__name__}"
        )
    return gold


def _require_index(index: object) -> CorpusIndex:
    if not isinstance(index, CorpusIndex):
        raise TypeError(
            f"index must be CorpusIndex; got {type(index).__name__}"
        )
    return index


def _require_hit(hit: object) -> Hit:
    if not isinstance(hit, Hit):
        raise TypeError(f"hit must be Hit; got {type(hit).__name__}")
    return hit


def _matches_gold(hit: Hit, gold: GoldQuestion) -> bool:
    """Хит принадлежит одной из эталонных единиц вопроса.

    Единственный предикат релевантности для всех метрик: документная единица
    ``(doc, None)`` покрывает любой чанк документа, секция — только свои.
    """
    hit_unit = hit.unit
    return any(unit.covers(hit_unit) for unit in gold.units)


def _ranked(
    hits: Iterable[Hit], k: int
) -> tuple[tuple[Hit, ...], tuple[Hit, ...]]:
    """Полная выдача и top-k с проверкой ``k`` и монотонности рангов."""
    validate_k(k)
    ordered = ordered_hits(hits)
    return ordered, ordered[:k]


def is_relevant(hit: Hit, gold: GoldQuestion, index: CorpusIndex) -> bool:
    """Релевантен ли хит эталону (REQ-8, ТЗ §2).

    Релевантность определяется **только** парой ``(document_id, parent_id)``
    хита и списком ``gold.parent_ids`` через :meth:`GoldUnit.covers`; тексты
    и скоры не участвуют. Документная единица ``(doc, None)`` покрывает любой
    чанк документа, включая чанки секций. ``index`` принимается для единой
    сигнатуры метрик и проверяется на тип; для решения о релевантности он не
    нужен (``N_rel`` используется в :func:`ndcg_at_k`).

    Raises:
        TypeError: аргумент не того типа.
    """
    _require_hit(hit)
    gold = _require_gold(gold)
    _require_index(index)
    return _matches_gold(hit, gold)


def recall_at_k(hits: Iterable[Hit], gold: GoldQuestion, k: int) -> float:
    """``Recall@k``: 1.0, если в top-k есть релевантный хит, иначе 0.0."""
    gold = _require_gold(gold)
    _, top = _ranked(hits, k)
    return 1.0 if any(_matches_gold(hit, gold) for hit in top) else 0.0


def precision_at_k(hits: Iterable[Hit], gold: GoldQuestion, k: int) -> float:
    """``Precision@k``: ``relevant / min(k, len(hits))`` (REQ-8).

    Короткая выдача не «добивается» нулями: знаменатель — фактическое число
    хитов. Пустая выдача — 0.0 без ``ZeroDivisionError``.
    """
    gold = _require_gold(gold)
    ordered, top = _ranked(hits, k)
    if not ordered:
        return 0.0
    relevant = sum(1 for hit in top if _matches_gold(hit, gold))
    return relevant / min(k, len(ordered))


def mrr_at_k(hits: Iterable[Hit], gold: GoldQuestion, k: int) -> float:
    """``MRR@k``: ``1/rank`` первого релевантного в top-k, иначе 0.0."""
    gold = _require_gold(gold)
    _, top = _ranked(hits, k)
    for hit in top:
        if _matches_gold(hit, gold):
            return 1.0 / hit.rank
    return 0.0


def ndcg_at_k(
    hits: Iterable[Hit], gold: GoldQuestion, k: int, index: CorpusIndex
) -> float:
    """``nDCG@k`` с бинарной релевантностью (REQ-8, ТЗ §2).

    ``DCG = Σ_{rel} 1/log2(rank+1)``, ``IDCG = Σ_{i=1..min(k, N_rel)}
    1/log2(i+1)``, где ``N_rel`` — число **различных** чанков индекса,
    покрытых эталонными единицами вопроса (:meth:`CorpusIndex.n_relevant`).
    ``N_rel`` считается тем же предикатом :meth:`GoldUnit.covers`, что и
    релевантность хитов, поэтому документная единица не завышает знаменатель.
    Если в индексе нет ни одного такого чанка (``IDCG = 0``), метрика равна
    0.0 — делить не на что.

    Устойчивость к краям: ``k > len(hits)`` обрабатывается срезом, пустая
    выдача даёт ``DCG = 0`` и ``nDCG = 0``.
    """
    gold = _require_gold(gold)
    index = _require_index(index)
    _, top = _ranked(hits, k)
    dcg = 0.0
    for hit in top:
        if _matches_gold(hit, gold):
            dcg += 1.0 / log2(hit.rank + 1)
    n_rel = index.n_relevant(gold.units)
    ideal_rank = min(k, n_rel)
    idcg = sum(1.0 / log2(position + 1) for position in range(1, ideal_rank + 1))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def _mean(values: Sequence[float]) -> float:
    """Среднее; пустая последовательность — 0.0 (нет вопросов — нет метрики)."""
    return sum(values) / len(values) if values else 0.0


def _group_means(
    per_question: Mapping[str, Mapping[str, float]],
    labels: Mapping[str, str] | None,
) -> Mapping[str, Mapping[str, float]]:
    """Macro-средние метрик по группам ``question_id → label``.

    Вопросы без метки и метки без вопроса пропускаются: разбивка не должна
    падать из-за неполного справочника форматов/документов.
    """
    if not labels:
        return MappingProxyType({})
    grouped: dict[str, list[Mapping[str, float]]] = {}
    for question_id, label in labels.items():
        row = per_question.get(str(question_id))
        if row is None:
            continue
        grouped.setdefault(str(label), []).append(row)
    result: dict[str, Mapping[str, float]] = {}
    for label, rows in grouped.items():
        keys = rows[0].keys()
        result[label] = MappingProxyType(
            {key: _mean([row[key] for row in rows]) for key in keys}
        )
    return MappingProxyType(result)


def evaluate_retrieval(
    questions: Iterable[GoldQuestion],
    hits_by_question: Mapping[str, Iterable[Hit]],
    index: CorpusIndex,
    ks: Sequence[int] = (1, 5, 10, 20),
    *,
    ndcg_ks: Sequence[int] = NDCG_KS,
    mrr_ks: Sequence[int] = MRR_KS,
    by_format: Mapping[str, str] | None = None,
    by_document: Mapping[str, str] | None = None,
) -> RetrievalMetrics:
    """Macro-средние ``Recall@k``, ``Precision@k``, ``nDCG@k``, ``MRR@k``.

    Args:
        questions: принятые эталонные вопросы (порядок не важен).
        hits_by_question: ``question_id`` → хиты в порядке ранжирования.
            Отсутствующий вопрос трактуется как пустая выдача: ошибка одного
            запроса не обнуляет прогон (REQ-16), а видна как нулевые метрики.
        index: снимок корпуса для ``N_rel`` в nDCG.
        ks: значения ``k`` для Recall/Precision (по умолчанию из REQ-8).
        ndcg_ks: значения ``k`` для nDCG (по умолчанию ``NDCG_KS``).
        mrr_ks: значения ``k`` для MRR (по умолчанию ``MRR_KS = (10,)``);
            срезы ``@20`` передаются явно (E6-T2), чтобы не менять канон.
        by_format: ``question_id → формат`` для разбивки (REQ-8).
        by_document: ``question_id → document_id`` для разбивки.

    Returns:
        :class:`RetrievalMetrics`; входные объекты не изменяются.

    Raises:
        TypeError: вопрос/хиты/индекс не того типа.
        ValueError: ``k <= 0`` или любой из списков ``k`` пуст.
        EvalDataError: повтор ``question_id`` или немонотонные ранги хитов.
    """
    index = _require_index(index)
    ks = tuple(ks)
    ndcg_ks = tuple(ndcg_ks)
    mrr_ks = tuple(mrr_ks)
    for name, values in (("ks", ks), ("ndcg_ks", ndcg_ks), ("mrr_ks", mrr_ks)):
        if not values:
            raise ValueError(f"{name} must not be empty")
        for k in values:
            validate_k(k)
    if not isinstance(hits_by_question, Mapping):
        raise TypeError("hits_by_question must be a Mapping[question_id, hits]")

    per_question: dict[str, dict[str, float]] = {}
    for gold in questions:
        gold = _require_gold(gold)
        if gold.question_id in per_question:
            raise EvalDataError(
                f"duplicate question_id {gold.question_id!r} in questions"
            )
        hits = tuple(hits_by_question.get(gold.question_id, ()))
        row: dict[str, float] = {}
        for k in ks:
            row[f"recall@{k}"] = recall_at_k(hits, gold, k)
        for k in ks:
            row[f"precision@{k}"] = precision_at_k(hits, gold, k)
        for k in ndcg_ks:
            row[f"ndcg@{k}"] = ndcg_at_k(hits, gold, k, index)
        for k in mrr_ks:
            row[f"mrr@{k}"] = mrr_at_k(hits, gold, k)
        per_question[gold.question_id] = row

    rows = tuple(per_question.values())
    mrr_at = {k: _mean([row[f"mrr@{k}"] for row in rows]) for k in mrr_ks}

    return RetrievalMetrics(
        questions=len(per_question),
        recall_at={k: _mean([row[f"recall@{k}"] for row in rows]) for k in ks},
        precision_at={
            k: _mean([row[f"precision@{k}"] for row in rows]) for k in ks
        },
        ndcg_at={k: _mean([row[f"ndcg@{k}"] for row in rows]) for k in ndcg_ks},
        mrr_at_10=mrr_at.get(MRR_K, 0.0),
        mrr_at=mrr_at,
        by_format=_group_means(per_question, by_format),
        by_document=_group_means(per_question, by_document),
    )
