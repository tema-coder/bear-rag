"""ParentIndex и parent-метрики поверх готовых артефактов E3 (REQ-9, AC-5).

Источник текстов родителей — ``eval/datasets/local/chunks/<document_id>.<chunker>.json``
(E2). Чанки **не перечанкируются**: они читаются как :class:`CorpusChunk`, а
сборка делегируется :class:`eval.metrics.models.CorpusIndex`, где порядок уже
зафиксирован правилами REQ-9:

* секция ``(document_id, parent_id)`` — все чанки по возрастанию ``chunk_order``;
* документная единица ``parent_id=None`` — все чанки документа по ``sequence``.

``expand_to_parents`` не используется. ``AnswerContainment`` — пересечение
«родитель извлечён» и «answer span есть в тексте родителя» (см.
:mod:`eval.metrics.parent`), нормализация — только
:func:`eval.text.normalize.normalize`.

Модуль лёгкий: stdlib + ``eval.metrics``/``eval.io``; тяжёлый ML-стек не
импортируется (TECH-4).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

from eval.config import EvalConfigError
from eval.datasets.labels import Label
from eval.errors import EvalDataError
from eval.io.jsonl import read_json
from eval.metrics import (
    PARENT_KS,
    CorpusChunk,
    CorpusIndex,
    GoldQuestion,
    GoldUnit,
    Hit,
    ParentMetrics,
    evaluate_parent,
)

__all__ = [
    "ParentIndex",
    "evaluate_parents",
    "parent_metrics_payload",
]

#: ``parent_id`` реального заголовка (``h_1``), а не ``doc_<uuid>``.
#: Тот же шаблон, что в ``eval/metrics/integrity.py`` (диагностика G-2).
_HEADER_PARENT_ID: Final[re.Pattern[str]] = re.compile(r"^h_\d+$")


@dataclass(frozen=True, slots=True)
class ParentIndex:
    """Снимок корпуса для сборки родителей из артефактов E2 (REQ-9).

    Attributes:
        chunks: все чанки корпуса (порядок не важен, хранится для диагностики).
        corpus: индекс E1; единственный источник порядка сборки и текстов.
        chunks_by_document: ``document_id`` → все чанки документа по
            ``sequence`` (документная единица).
        chunks_by_parent: ``(document_id, parent_id)`` → чанки секции по
            ``chunk_order``.
        chunk_to_parent: ``chunk_id`` → собственная единица чанка.
        parents: ``document_id`` → множество фактических ``parent_id``
            (``None`` — документная единица, если такие чанки есть).
    """

    chunks: tuple[CorpusChunk, ...]
    corpus: CorpusIndex
    chunks_by_document: Mapping[str, tuple[CorpusChunk, ...]]
    chunks_by_parent: Mapping[tuple[str, str], tuple[CorpusChunk, ...]]
    chunk_to_parent: Mapping[str, GoldUnit]
    parents: Mapping[str, frozenset[str | None]]

    @classmethod
    def from_chunks(cls, chunks: Iterable[CorpusChunk]) -> "ParentIndex":
        """Строит индекс без перечанкинга; ``chunk_id`` обязан быть уникален.

        Raises:
            TypeError: элемент не :class:`CorpusChunk`.
            EvalDataError: повтор ``chunk_id``.
        """
        snapshot = tuple(chunks)
        corpus = CorpusIndex.from_chunks(snapshot)
        document_ids = sorted(
            unit.document_id
            for unit in corpus.chunks_by_unit
            if unit.parent_id is None
        )
        by_document: dict[str, tuple[CorpusChunk, ...]] = {}
        by_parent: dict[tuple[str, str], tuple[CorpusChunk, ...]] = {}
        parents: dict[str, frozenset[str | None]] = {}
        for document_id in document_ids:
            document_chunks = corpus.chunks_of(GoldUnit(document_id, None))
            by_document[document_id] = document_chunks
            parents[document_id] = frozenset(
                chunk.parent_id for chunk in document_chunks
            )
            for parent_id in parents[document_id]:
                if parent_id is None:
                    continue
                by_parent[(document_id, parent_id)] = corpus.chunks_of(
                    GoldUnit(document_id, parent_id)
                )
        return cls(
            chunks=snapshot,
            corpus=corpus,
            chunks_by_document=MappingProxyType(by_document),
            chunks_by_parent=MappingProxyType(by_parent),
            chunk_to_parent=corpus.unit_by_chunk,
            parents=MappingProxyType(parents),
        )

    @classmethod
    def from_chunks_dir(
        cls, chunks_dir: Path, chunker: str
    ) -> "ParentIndex":
        """Читает ``chunks/*.<chunker>.json`` (E2) и собирает индекс.

        Args:
            chunks_dir: каталог ``chunks/``.
            chunker: конфиг чанкинга (имя артефактов).

        Returns:
            :class:`ParentIndex`; отсутствующие артефакты дают пустой индекс
            (вызывающий фиксирует пропавшие документы как ``failed``).

        Raises:
            EvalConfigError: пустой ``chunker``.
            EvalDataError: артефакт битый или не содержит ``chunks``.
        """
        if not isinstance(chunker, str) or not chunker:
            raise EvalConfigError("chunker must be a non-empty string")
        chunks: list[CorpusChunk] = []
        for path in sorted(Path(chunks_dir).glob(f"*.{chunker}.json")):
            artifact = read_json(path)
            if not isinstance(artifact, Mapping):
                raise EvalDataError(
                    f"chunk artifact {path.name!r} is not an object"
                )
            document_id = artifact.get("document_id")
            if not isinstance(document_id, str) or not document_id.strip():
                raise EvalDataError(
                    f"chunk artifact {path.name!r} has no document_id"
                )
            records = artifact.get("chunks")
            if not isinstance(records, list):
                raise EvalDataError(
                    f"chunk artifact {path.name!r} has no chunks list"
                )
            for record in records:
                if not isinstance(record, Mapping):
                    raise EvalDataError(
                        f"chunk artifact {path.name!r} has a non-object chunk"
                    )
                # Новый dict: запись артефакта не мутируется (AGENTS.md п.7).
                chunks.append(
                    CorpusChunk.from_payload(
                        {**record, "document_id": document_id}
                    )
                )
        return cls.from_chunks(chunks)

    # --- Сборка родителя -------------------------------------------------- #

    def parent_text(self, document_id: str, parent_id: str | None) -> str:
        """Текст родителя по REQ-9; отсутствующая единица — ``""``.

        Для ``parent_id=None`` возвращаются **все** чанки документа по
        ``sequence``; для секции — чанки по ``chunk_order``. Порядок задан
        :class:`CorpusIndex`, повторной сортировки нет.
        """
        return self.corpus.parent_text(GoldUnit(document_id, parent_id))

    def parents_of(self, document_id: str) -> frozenset[str | None]:
        """Фактические ``parent_id`` документа (пустое множество, если нет)."""
        return self.parents.get(document_id, frozenset())

    def has_document(self, document_id: str) -> bool:
        """Есть ли документ в индексе (для ``failed`` при пропаже, AC-11)."""
        return document_id in self.chunks_by_document

    # --- Диагностика и сводка -------------------------------------------- #

    @property
    def chunks_total(self) -> int:
        """Число чанков корпуса."""
        return len(self.chunks)

    def parent_id_coverage(self) -> float:
        """Доля чанков с непустым ``parent_id`` (диагностика G-2)."""
        if not self.chunks:
            return 0.0
        covered = sum(
            1 for chunk in self.chunks if chunk.parent_id is not None
        )
        return covered / len(self.chunks)

    def header_parent_share(self) -> float:
        """Доля чанков с ``parent_id`` реального заголовка (``h_*``, G-2)."""
        if not self.chunks:
            return 0.0
        headers = sum(
            1
            for chunk in self.chunks
            if chunk.parent_id is not None
            and _HEADER_PARENT_ID.match(chunk.parent_id)
        )
        return headers / len(self.chunks)

    def assembly_summary(self) -> dict[str, Any]:
        """``parent_assembly`` для ``run.json`` (REQ-9, E3-T4).

        ``mode`` — какое правило порядка задействовано в корпусе:
        ``sequence_fallback``, если есть чанки с ``parent_id=None``, иначе
        ``chunk_order``. ``parents_total`` — число фактических родительских
        единиц (``parents_of`` по всем документам), ``chunks_total`` — чанков.
        """
        fallback = any(chunk.parent_id is None for chunk in self.chunks)
        return {
            "mode": "sequence_fallback" if fallback else "chunk_order",
            "parents_total": sum(len(values) for values in self.parents.values()),
            "chunks_total": self.chunks_total,
        }

    def diagnostics(self) -> dict[str, float]:
        """Диагностические доли слоя 3 (без интерпретации, G-2)."""
        return {
            "header_parent_share": self.header_parent_share(),
            "parent_id_coverage": self.parent_id_coverage(),
        }


def _hits_from_record(row: Mapping[str, Any]) -> tuple[Hit, ...]:
    """Хиты одной строки ``per_query.jsonl`` → :class:`Hit` (1-based rank)."""
    raw_hits = row.get("hits")
    if raw_hits is None:
        return ()
    if isinstance(raw_hits, (str, bytes)) or not isinstance(
        raw_hits, Sequence
    ):
        raise EvalDataError("per_query row hits must be a sequence")
    hits: list[Hit] = []
    for hit in raw_hits:
        if not isinstance(hit, Mapping):
            raise EvalDataError("per_query hit must be an object")
        try:
            chunk_id = hit["chunk_id"]
            document_id = hit["document_id"]
            rank = hit["rank"]
        except KeyError as exc:
            raise EvalDataError(
                f"per_query hit is missing {exc.args[0]!r}"
            ) from exc
        hits.append(
            Hit(
                chunk_id=chunk_id,
                document_id=document_id,
                parent_id=hit.get("parent_id"),
                rank=rank,
            )
        )
    return tuple(hits)


def evaluate_parents(
    records: Iterable[Mapping[str, Any]],
    parent_index: ParentIndex,
    labels: Iterable[Label],
    *,
    ks: Sequence[int] = PARENT_KS,
) -> ParentMetrics:
    """ParentRecall/AnswerContainment по журналу **одного** режима (REQ-9).

    Args:
        records: строки ``per_query.jsonl`` одного ``mode`` (лишние режимы
            вызывающий отфильтровывает сам; повтор ``question_id`` — ошибка).
        parent_index: сборка родителей из артефактов E2.
        labels: принятые эталоны; источник ``parent_ids``/``answer_span`` и
            разбивки по ``question_type``.
        ks: глубина выдачи (по умолчанию ``1/5/10``).

    Returns:
        :class:`ParentMetrics` с диагностиками ``header_parent_share`` и
        ``parent_id_coverage``. Пропавший документ даёт пустой текст родителя
        (containment 0), а не исключение: инцидент фиксирует вызывающий
        (AC-11).

    Raises:
        TypeError: аргументы не тех типов.
        EvalDataError: повтор ``question_id`` в журнале режима.
    """
    if not isinstance(parent_index, ParentIndex):
        raise TypeError(
            f"parent_index must be ParentIndex; "
            f"got {type(parent_index).__name__}"
        )
    label_list = tuple(labels)
    gold: list[GoldQuestion] = []
    by_question_type: dict[str, str] = {}
    for label in label_list:
        if not isinstance(label, Label):
            raise TypeError(
                f"labels must contain Label; got {type(label).__name__}"
            )
        gold.append(
            GoldQuestion(
                question_id=label.question_id,
                document_id=label.document_id,
                parent_ids=label.parent_ids,
                answer_span=label.answer_span,
            )
        )
        by_question_type[label.question_id] = label.question_type

    hits_by_question: dict[str, tuple[Hit, ...]] = {}
    for row in records:
        if not isinstance(row, Mapping):
            raise TypeError("records must contain mappings")
        question_id = row.get("question_id")
        if not isinstance(question_id, str) or not question_id.strip():
            raise EvalDataError("per_query row has no question_id")
        if question_id in hits_by_question:
            raise EvalDataError(
                f"duplicate question_id {question_id!r} in one mode"
            )
        hits_by_question[question_id] = _hits_from_record(row)

    parent_texts = {
        unit: parent_index.parent_text(unit.document_id, unit.parent_id)
        for question in gold
        for unit in question.units
    }
    metrics = evaluate_parent(
        tuple(gold),
        hits_by_question,
        parent_index.corpus,
        parent_texts,
        ks=ks,
        by_format=by_question_type,
    )
    return replace(
        metrics,
        header_parent_share=parent_index.header_parent_share(),
        parent_id_coverage=parent_index.parent_id_coverage(),
    )


def parent_metrics_payload(
    metrics: ParentMetrics, labels: Iterable[Label]
) -> dict[str, Any]:
    """``metrics.parent.<mode>`` для ``run.json`` (REQ-13, E3-T4).

    ``by_question_type`` — разбивка E1 ``by_format``, переименованная по
    смыслу (в E3-T4 группировка идёт по ``question_type`` эталона). Числа
    берутся из :class:`ParentMetrics` без пересчёта.
    """
    counts: dict[str, int] = {}
    for label in labels:
        counts[label.question_type] = counts.get(label.question_type, 0) + 1
    overall = {
        **{key: float(value) for key, value in metrics.flat().items()},
        "questions": metrics.questions,
        "header_parent_share": float(metrics.header_parent_share),
        "parent_id_coverage": float(metrics.parent_id_coverage),
    }
    by_type = {
        str(label): {
            **{key: float(value) for key, value in values.items()},
            "questions": counts.get(str(label), 0),
        }
        for label, values in metrics.by_format.items()
    }
    return {"overall": overall, "by_question_type": by_type}
