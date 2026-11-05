"""Parent-метрики: ParentRecall и AnswerContainment (REQ-9, AC-5, ADR-008).

Слой 3 отвечает на вопрос «достаточно ли контекста»: найден ли **родительский
раздел** вопроса и лежит ли в нём эталонный ``answer_span``. Оценка
детерминированная, без LLM и без генерации (ADR-007).

Сборка родителя (ТЗ §2, REQ-9):

* для секции ``(document_id, parent_id)`` — конкатенация **всех** её чанков
  по возрастанию ``metadata["chunk_order"]``;
* для документной единицы ``parent_id=None`` — **все** чанки документа по
  ``sequence``;
* разделитель — ``"\\n"``; чанки берутся из корпуса (:class:`CorpusIndex`), а
  не из выдачи: ``expand_to_parents`` не используется, иначе терялись бы
  чанки без заголовков.

``answer_containment_at_k`` — **пересечение** «эталонный родитель извлечён в
top-k» и «``answer_span`` найден после ``normalize`` в тексте родителя», а не
условная вероятность: если родитель не извлечён, метрика 0.0, даже если
``answer_span`` где-то в корпусе есть.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from eval.errors import EvalDataError
from eval.metrics.models import (
    CorpusChunk,
    CorpusIndex,
    GoldQuestion,
    GoldUnit,
    Hit,
    ordered_hits,
    validate_k,
)
from eval.text.normalize import contains_normalized

__all__ = [
    "ParentMetrics",
    "answer_containment_at_k",
    "build_parent_text",
    "evaluate_parent",
    "parent_recall_at_k",
]

#: k для parent-метрик в отчёте (REQ-9: ``ParentRecall@1/5/10``;
#: ``@20`` добавлен запросом владельца E6-T2).
PARENT_KS: Final[tuple[int, ...]] = (1, 5, 10, 20)


@dataclass(frozen=True, slots=True)
class ParentMetrics:
    """Macro-средние parent-метрики слоя 3 (REQ-9).

    ``parent_recall_at`` и ``answer_containment_at`` — по всем ``ks`` прогона;
    разбивки ``by_format``/``by_document`` необязательны и имеют ту же форму,
    что у :class:`eval.metrics.retrieval.RetrievalMetrics` (плоские ключи
    ``parent_recall@k``/``answer_containment@k``).
    """

    questions: int
    parent_recall_at: Mapping[int, float]
    answer_containment_at: Mapping[int, float]
    by_format: Mapping[str, Mapping[str, float]]
    by_document: Mapping[str, Mapping[str, float]]
    #: Диагностика E3-T4 (G-2): доля чанков с ``parent_id`` реального заголовка.
    header_parent_share: float = 0.0
    #: Диагностика E3-T4: доля чанков с непустым ``parent_id`` (у маппера 1.0).
    parent_id_coverage: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "parent_recall_at",
            MappingProxyType(dict(sorted(self.parent_recall_at.items()))),
        )
        object.__setattr__(
            self,
            "answer_containment_at",
            MappingProxyType(dict(sorted(self.answer_containment_at.items()))),
        )
        object.__setattr__(self, "by_format", _freeze_groups(self.by_format))
        object.__setattr__(
            self, "by_document", _freeze_groups(self.by_document)
        )
        object.__setattr__(
            self, "header_parent_share", float(self.header_parent_share)
        )
        object.__setattr__(
            self, "parent_id_coverage", float(self.parent_id_coverage)
        )

    def flat(self) -> dict[str, float]:
        """Плоский ``dict`` для ``metrics.csv`` (ключи ``parent_recall@k``)."""
        result: dict[str, float] = {}
        for k, value in self.parent_recall_at.items():
            result[f"parent_recall@{k}"] = float(value)
        for k, value in self.answer_containment_at.items():
            result[f"answer_containment@{k}"] = float(value)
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


def _require_parent_texts(
    parent_texts: object,
) -> Mapping[GoldUnit, str]:
    if not isinstance(parent_texts, Mapping):
        raise TypeError("parent_texts must be a Mapping[GoldUnit, str]")
    return parent_texts  # type: ignore[return-value]


def _ranked(
    hits: Iterable[Hit], k: int
) -> tuple[tuple[Hit, ...], tuple[Hit, ...]]:
    """Полная выдача и top-k с проверкой ``k`` и монотонности рангов."""
    validate_k(k)
    ordered = ordered_hits(hits)
    return ordered, ordered[:k]


def _unit_text(chunks: Sequence[CorpusChunk]) -> str:
    """Текст родителя из чанков корпуса, уже упорядоченных индексом."""
    return "\n".join(chunk.text for chunk in chunks)


def build_parent_text(
    hits: Iterable[Hit],
    chunks_by_unit: Mapping[GoldUnit, Sequence[CorpusChunk]],
) -> dict[GoldUnit, str]:
    """Собирает текст родителя для каждой единицы из выдачи (REQ-9).

    Чанки берутся **из корпуса**: ``chunks_by_unit`` — это
    :attr:`eval.metrics.models.CorpusIndex.chunks_by_unit`, где порядок уже
    зафиксирован (секция — ``chunk_order``, документ — ``sequence``). Порядок
    самой выдачи на текст родителя не влияет.

    Args:
        hits: хиты в порядке ранжирования; повторы единицы игнорируются.
        chunks_by_unit: единица → её чанки в порядке сборки.

    Returns:
        Новый ``dict``: единица → текст родителя (``"\\n"`` между чанками).
        Единица, отсутствующая в корпусе, получает ``""`` — вызывающий видит
        пропуск, а не исключение (REQ-16).

    Raises:
        TypeError: аргументы не того типа.
        EvalDataError: ранги хитов не возрастают.
    """
    if not isinstance(chunks_by_unit, Mapping):
        raise TypeError("chunks_by_unit must be a Mapping[GoldUnit, sequence]")
    texts: dict[GoldUnit, str] = {}
    for hit in ordered_hits(hits):
        unit = hit.unit
        if unit in texts:
            continue
        chunks = chunks_by_unit.get(unit, ())
        if isinstance(chunks, (str, bytes)):
            raise TypeError("chunks_by_unit values must be sequences of CorpusChunk")
        for chunk in chunks:
            if not isinstance(chunk, CorpusChunk):
                raise TypeError(
                    "chunks_by_unit values must contain CorpusChunk; "
                    f"got {type(chunk).__name__}"
                )
        texts[unit] = _unit_text(tuple(chunks))
    return texts


def parent_recall_at_k(
    hits: Iterable[Hit], gold: GoldQuestion, k: int
) -> float:
    """Доля эталонных родителей среди родителей top-k (REQ-9).

    ``multi_section``: два эталонных родителя, найден один → ``0.5``.
    Лишние (не эталонные) родители в выдаче не штрафуют: метрика — покрытие
    эталона, а не точность списка родителей. Покрытие проверяется предикатом
    :meth:`GoldUnit.covers`: документная единица довольствуется любым чанком
    документа (как ``is_relevant``/``N_rel``).
    """
    gold = _require_gold(gold)
    _, top = _ranked(hits, k)
    retrieved = {hit.unit for hit in top}
    # Документная единица покрывает любой чанк документа (GoldUnit.covers) —
    # тот же предикат, что у is_relevant/N_rel.
    covered = sum(
        1
        for unit in gold.units
        if any(unit.covers(own) for own in retrieved)
    )
    return covered / len(gold.units)


def answer_containment_at_k(
    hits: Iterable[Hit],
    gold: GoldQuestion,
    k: int,
    parent_texts: Mapping[GoldUnit, str],
) -> float:
    """1.0, если эталонный родитель извлечён и содержит answer span (REQ-9).

    Проверка — пересечение двух условий:

    1. эталонная единица вопроса извлечена в top-k: хит принадлежит ей по
       :meth:`GoldUnit.covers` (документная единица покрывает любой чанк
       документа);
    2. в тексте этой единицы (конкатенация её чанков) после
       :func:`eval.text.normalize.normalize` есть ``gold.answer_span``.

    Для ``multi_section`` достаточно любого из эталонных родителей. Если
    родитель не извлечён — 0.0, независимо от того, что ``answer_span`` есть
    в корпусе: это не условная вероятность.

    Args:
        hits: хиты в порядке ранжирования.
        gold: эталонный вопрос.
        k: глубина выдачи.
        parent_texts: единица → полный текст родителя (см.
            :func:`build_parent_text`); отсутствующая единица — ``""``.

    Returns:
        ``1.0`` или ``0.0``.

    Raises:
        TypeError: аргументы не того типа.
        EvalDataError: ранги хитов не возрастают.
    """
    gold = _require_gold(gold)
    texts = _require_parent_texts(parent_texts)
    _, top = _ranked(hits, k)
    retrieved = {hit.unit for hit in top}
    for unit in gold.units:
        if not any(unit.covers(own) for own in retrieved):
            continue
        if contains_normalized(texts.get(unit, ""), gold.answer_span):
            return 1.0
    return 0.0


def _mean(values: Sequence[float]) -> float:
    """Среднее; пустая последовательность — 0.0."""
    return sum(values) / len(values) if values else 0.0


def _group_means(
    per_question: Mapping[str, Mapping[str, float]],
    labels: Mapping[str, str] | None,
) -> Mapping[str, Mapping[str, float]]:
    """Macro-средние по группам ``question_id → label`` (как в retrieval)."""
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


def evaluate_parent(
    questions: Iterable[GoldQuestion],
    hits_by_question: Mapping[str, Iterable[Hit]],
    index: CorpusIndex,
    parent_texts: Mapping[GoldUnit, str],
    ks: Sequence[int] = PARENT_KS,
    *,
    by_format: Mapping[str, str] | None = None,
    by_document: Mapping[str, str] | None = None,
) -> ParentMetrics:
    """Macro-средние ``ParentRecall@k`` и ``AnswerContainment@k`` (REQ-9).

    Args:
        questions: принятые эталонные вопросы.
        hits_by_question: ``question_id`` → хиты в порядке ранжирования;
            отсутствующий вопрос — пустая выдача (REQ-16).
        index: снимок корпуса; используется как источник текста родителя,
            если единицы нет в ``parent_texts`` (например, вызывающий собрал
            тексты только по извлечённым родителям).
        parent_texts: единица → текст родителя; приоритетнее индекса.
        ks: значения ``k`` (по умолчанию ``1/5/10`` из REQ-9).
        by_format: ``question_id → формат``.
        by_document: ``question_id → document_id``.

    Returns:
        :class:`ParentMetrics`; входные объекты не изменяются.

    Raises:
        TypeError: аргумент не того типа.
        ValueError: ``k <= 0`` или ``ks`` пуст.
        EvalDataError: повтор ``question_id`` или немонотонные ранги.
    """
    index = _require_index(index)
    provided = _require_parent_texts(parent_texts)
    ks = tuple(ks)
    if not ks:
        raise ValueError("ks must not be empty")
    for k in ks:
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
        # Недостающие тексты добираются из индекса: снимок корпуса — источник
        # истины, переданная карта может быть частичной.
        texts: dict[GoldUnit, str] = {}
        for unit in gold.units:
            if unit in provided:
                texts[unit] = provided[unit]
            else:
                texts[unit] = index.parent_text(unit)
        row: dict[str, float] = {}
        for k in ks:
            row[f"parent_recall@{k}"] = parent_recall_at_k(hits, gold, k)
        for k in ks:
            row[f"answer_containment@{k}"] = answer_containment_at_k(
                hits, gold, k, texts
            )
        per_question[gold.question_id] = row

    rows = tuple(per_question.values())
    return ParentMetrics(
        questions=len(per_question),
        parent_recall_at={
            k: _mean([row[f"parent_recall@{k}"] for row in rows]) for k in ks
        },
        answer_containment_at={
            k: _mean([row[f"answer_containment@{k}"] for row in rows])
            for k in ks
        },
        by_format=_group_means(per_question, by_format),
        by_document=_group_means(per_question, by_document),
    )
