"""Валидация эталонов против корпуса: причины отказа и отчёт (REQ-4, REQ-5).

Проверки детерминированы и офлайн (REQ-17): никаких LLM-вызовов, сети и
повторного парсинга. Вход — сырые строки ``labels.jsonl`` (mapping) или уже
собранные :class:`~eval.datasets.labels.Label`; корпус читается из артефактов
E2-T2/E2-T3: ``extracted/<document_id>.meta.json`` и
``chunks/<document_id>.<chunker>.json``.

Порядок проверок одной строки (первая сработавшая причина побеждает, поэтому
``labels_rejected.jsonl`` объясняет отказ однозначно):

1. схема (:func:`eval.datasets.labels.schema_problem`);
2. уникальность ``question_id``;
3. документ есть в манифесте, ``meta.status == "ok"``;
4. ``judge_verdict == "accept"``;
5. ``source_sha256`` совпадает с **``meta["markdown_sha256"]``** (sha256
   выгруженного Markdown, REQ-4); только при отсутствии ``markdown_sha256``
   (старые артефакты) — fallback на ``meta["source_sha256"]`` с записью
   ``source_sha256_fallback`` в ``degraded_reasons``;
6. ``parent_ids`` существуют среди ``parent_id`` чанков документа;
7. ``answer_span`` после нормализации — подстрока конкатенации **всех**
   чанков указанных родителей (``parent_id=None`` — все чанки по
   ``sequence``, ТЗ §2/ADR-008);
8. Jaccard нормализованных токенов вопроса с принятыми вопросами ``< 0.9``.
   Внутри одного ``document_id`` пары сравниваются всегда; между разными
   документами — только если различается ``content_group``
   (= ``meta["markdown_sha256"]``). Документы с одинаковым ``content_group``
   (RISK-13: ``gost_report.{doc,odt,rtf,docx}`` дают идентичный Markdown)
   могут иметь похожие вопросы: такие кросс-документные пары пропускаются и
   считаются в ``ValidationReport.skipped_cross_group_pairs``;
9. анти-тривиальность RISK-10: доля уникальных токенов ``answer_span``,
   входящих в вопрос, ``< 0.8``.

После попроверочных отказов применяются ограничения уровня документа:
не больше :data:`TARGET_PER_DOCUMENT` вопросов на документ; целевое
распределение ``3 text / 1 table / 1 multi_section`` с допустимыми заменами
(нет табличных чанков → ``table→text``; меньше двух родительских секций →
``multi_section→text``). Всё непокрытое попадает в ``degraded_reasons``,
лишние строки — в отказы с причиной ``type_distribution``.

Профиль ``table_only_document`` (B-E8) применяется к документу, у которого
**все** чанки табличные, и приоритетнее обычных подстановок: эффективная цель
— ``{text: 0, table: TARGET_PER_DOCUMENT, multi_section: 0}``, в
``degraded_reasons`` пишется ``table_only_document: <document_id>`` вместо
``type_substitution``/``type_deficit`` этого документа.

Явный профиль документа (:class:`DocumentProfile`, файл
``labels_profile.json``) применяется **после** автоматических подстановок и
**заменяет** эффективные цели документа; в ``degraded_reasons`` пишется
``profile_override: <document_id>: <reason_code> (text=4, table=1, multi_section=0)``
вместо ``type_substitution`` этого документа. Приоритет профилей:
``table_only_document`` > ``profile_override`` > автоматические подстановки.
Документ без записи в профиле валидируется по прежним правилам. Профиль
читается из JSON (:func:`load_profile`) и валидируется строго: версия схемы,
известный ``document_id``, ключи ``targets`` из :data:`QUESTION_TYPES`,
неотрицательные значения, сумма ``TARGET_PER_DOCUMENT``, непустой
``reason_code`` (``[a-z0-9_]+``), отсутствие дублей.

``strict=True`` (по умолчанию) требует ровно
``TARGET_PER_DOCUMENT × ok_documents`` принятых строк, отсутствия отказов и
совпадения распределения; нарушение — :attr:`ValidationReport.strict_ok`
``False`` (CLI возвращает код 2). ``strict=False`` (permissive) не бросает
исключение и только фиксирует недобор в отчёте.

Сообщения об отказах не содержат текстов документов/ответов: только
``question_id``, идентификаторы родителей и числовые метрики.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

from eval.datasets.audit import AUDIT_AGREEMENT_THRESHOLD
from eval.datasets.labels import (
    LABELS_FILE,
    QUESTION_TYPES,
    REJECTED_FILE,
    Label,
    label_from_row,
    label_to_row,
    schema_problem,
    write_labels,
)
from eval.errors import EvalDataError
from eval.io.jsonl import read_json, write_jsonl
from eval.text.normalize import contains_normalized, normalize

__all__ = [
    "JACCARD_THRESHOLD",
    "PROFILE_SCHEMA_VERSION",
    "REASONS",
    "TARGET_PER_DOCUMENT",
    "TARGET_TYPE_DISTRIBUTION",
    "TRIVIAL_SHARE_THRESHOLD",
    "DocumentProfile",
    "RejectedLabel",
    "ValidationReport",
    "load_profile",
    "validate_labels",
    "write_validation_outputs",
]

#: Сколько вопросов требуется на ``ok``-документ (REQ-4).
TARGET_PER_DOCUMENT: Final[int] = 5

#: Целевое распределение типов на документ до допустимых замен (REQ-4).
TARGET_TYPE_DISTRIBUTION: Final[Mapping[str, int]] = MappingProxyType(
    {"text": 3, "table": 1, "multi_section": 1}
)

#: Версия схемы файла явного профиля документов (``labels_profile.json``).
PROFILE_SCHEMA_VERSION: Final[int] = 1

#: Машиночитаемый ``reason_code`` профиля: только нижний регистр/цифры/``_``.
_REASON_CODE_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9_]+$")

#: Сходство вопросов (Jaccard по нормализованным токенам) должно быть ниже (REQ-5).
JACCARD_THRESHOLD: Final[float] = 0.9

#: Доля токенов ``answer_span``, допустимая в вопросе (RISK-10).
TRIVIAL_SHARE_THRESHOLD: Final[float] = 0.8

#: Машиночитаемые причины отказа. Список стабилен: по нему строятся отчёты.
REASONS: Final[tuple[str, ...]] = (
    "schema",
    "duplicate_question_id",
    "document_unknown",
    "document_not_ok",
    "judge_verdict",
    "source_sha256_mismatch",
    "chunks_missing",
    "parent_unknown",
    "span_not_found",
    "duplicate_question",
    "trivial_answer",
    "too_many_questions",
    "type_distribution",
)

#: Порядок предпочтения артефактов чанкинга: основной конфиг REQ-2.
_CHUNKER_ORDER: Final[tuple[str, ...]] = ("recursive", "token")

#: Родительская единица «документ целиком» у маппера: ``doc_<document_id>``.
_DOC_PARENT_PREFIX: Final[str] = "doc_"


@dataclass(frozen=True, slots=True)
class DocumentProfile:
    """Явный профиль распределения типов одного документа (B-E8-аналог).

    Задаётся только данными (``labels_profile.json``), не кодом: ``document_id``
    приходит из файла, поэтому профиль аудируем и не хардкодит корпус.
    ``targets`` нормализуется к полному набору :data:`QUESTION_TYPES`
    (отсутствующие ключи — ``0``); сумма обязана быть
    :data:`TARGET_PER_DOCUMENT`. ``reason_code`` — машиночитаемая причина
    (``no_cross_section_answer``): попадает в ``degraded_reasons``.

    Raises:
        ValueError: пустой ``document_id``, неизвестный тип вопроса,
            отрицательное значение, неверная сумма или пустой/невалидный
            ``reason_code``.
    """

    document_id: str
    targets: Mapping[str, int]
    reason_code: str

    def __post_init__(self) -> None:
        if not isinstance(self.document_id, str) or not self.document_id.strip():
            raise ValueError("profile document_id must be a non-empty string")
        if not isinstance(self.targets, Mapping):
            raise ValueError("profile targets must be a mapping")
        unknown = sorted(
            key for key in self.targets if key not in QUESTION_TYPES
        )
        if unknown:
            raise ValueError(
                "profile targets contain unknown question types: "
                + ", ".join(unknown)
            )
        normalized: dict[str, int] = {}
        for question_type in QUESTION_TYPES:
            value = self.targets.get(question_type, 0)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(
                    f"profile target {question_type!r} must be int"
                )
            if value < 0:
                raise ValueError(
                    f"profile target {question_type!r} must be non-negative"
                )
            normalized[question_type] = value
        total = sum(normalized.values())
        if total != TARGET_PER_DOCUMENT:
            raise ValueError(
                f"profile targets for {self.document_id!r} sum to {total}, "
                f"expected {TARGET_PER_DOCUMENT}"
            )
        if not isinstance(self.reason_code, str) or not _REASON_CODE_RE.fullmatch(
            self.reason_code
        ):
            raise ValueError(
                "profile reason_code must match [a-z0-9_]+ "
                f"(got {self.reason_code!r})"
            )
        object.__setattr__(self, "document_id", self.document_id.strip())
        object.__setattr__(self, "targets", MappingProxyType(normalized))

    def as_degraded_reason(self) -> str:
        """Строка ``degraded_reasons``: ``profile_override: id: code (...)``."""
        distribution = ", ".join(
            f"{question_type}={self.targets[question_type]}"
            for question_type in QUESTION_TYPES
        )
        return (
            f"profile_override: {self.document_id}: {self.reason_code} "
            f"({distribution})"
        )


@dataclass(frozen=True, slots=True)
class RejectedLabel:
    """Строка ``labels_rejected.jsonl``: кто и почему отклонён (REQ-5)."""

    question_id: str
    reason: str
    details: str

    def to_row(self) -> dict[str, str]:
        """Строка JSONL ровно с ключами ``question_id``/``reason``/``details``."""
        return {
            "question_id": self.question_id,
            "reason": self.reason,
            "details": self.details,
        }


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Результат валидации: принятые эталоны, отказы и покрытие (REQ-4/REQ-5).

    ``accepted`` отсортирован по ``(document_id, question_id)``; путь записи
    не важен — :func:`write_validation_outputs` сохранит тот же порядок.
    """

    accepted: tuple[Label, ...]
    rejected: tuple[RejectedLabel, ...]
    strict: bool
    ok_documents: int
    documents_with_labels: int
    expected_per_document: int
    per_document: Mapping[str, int]
    degraded_reasons: tuple[str, ...]
    distribution_ok: bool
    content_groups: Mapping[str, int]
    skipped_cross_group_pairs: int
    audit_agreement: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "per_document",
            MappingProxyType(
                {
                    str(document_id): int(count)
                    for document_id, count in sorted(self.per_document.items())
                }
            ),
        )
        object.__setattr__(
            self,
            "content_groups",
            MappingProxyType(
                {
                    str(group): int(count)
                    for group, count in sorted(self.content_groups.items())
                }
            ),
        )
        if self.skipped_cross_group_pairs < 0:
            raise ValueError("skipped_cross_group_pairs must be non-negative")

    @property
    def rows(self) -> int:
        """Число принятых эталонов."""
        return len(self.accepted)

    @property
    def expected_total(self) -> int:
        """``target_per_document × ok_documents`` — знаменатель strict-режима."""
        return self.expected_per_document * self.ok_documents

    @property
    def strict_ok(self) -> bool:
        """Выполнен ли строгий контракт REQ-4 (ровно 5 × ok и без отказов)."""
        return (
            self.rows == self.expected_total
            and not self.rejected
            and self.distribution_ok
        )

    @property
    def labels_unreliable(self) -> bool:
        """Флаг REQ-26: согласие аудита ниже :data:`AUDIT_AGREEMENT_THRESHOLD`."""
        return (
            self.audit_agreement is not None
            and self.audit_agreement < AUDIT_AGREEMENT_THRESHOLD
        )

    def with_audit_agreement(self, agreement: float) -> "ValidationReport":
        """Новый отчёт с зафиксированным согласием ручного аудита (REQ-26).

        Raises:
            TypeError: ``agreement`` не число.
            ValueError: ``agreement`` вне ``[0, 1]``.
        """
        if isinstance(agreement, bool) or not isinstance(
            agreement, (int, float)
        ):
            raise TypeError("audit agreement must be a number")
        value = float(agreement)
        if not 0.0 <= value <= 1.0:
            raise ValueError("audit agreement must be in [0, 1]")
        return replace(self, audit_agreement=value)

    def to_dict(self) -> dict[str, Any]:
        """Плоский отчёт для печати/сериализации (без текстов документов)."""
        return {
            "strict": self.strict,
            "rows": self.rows,
            "expected_total": self.expected_total,
            "ok_documents": self.ok_documents,
            "documents_with_labels": self.documents_with_labels,
            "per_document": dict(self.per_document),
            "content_groups": dict(self.content_groups),
            "skipped_cross_group_pairs": self.skipped_cross_group_pairs,
            "rejected": len(self.rejected),
            "distribution_ok": self.distribution_ok,
            "strict_ok": self.strict_ok,
            "degraded_reasons": list(self.degraded_reasons),
            "audit_agreement": self.audit_agreement,
            "labels_unreliable": self.labels_unreliable,
        }


@dataclass(frozen=True, slots=True)
class _DocChunks:
    """Чанки одного документа из артефакта ``chunks/`` (для проверок span)."""

    document_id: str
    chunker: str
    chunks: tuple[Mapping[str, Any], ...]


def _as_int(value: object, default: int = 0) -> int:
    """Неотрицательный ``int`` или ``default`` (``bool`` не считается int)."""
    if isinstance(value, bool) or not isinstance(value, int):
        return default
    return value


def _chunk_parent(record: Mapping[str, Any]) -> str | None:
    """``parent_id`` чанка; пустая строка нормализуется в ``None``."""
    value = record.get("parent_id")
    if not isinstance(value, str):
        return None
    return value.strip() or None


def _chunk_text(record: Mapping[str, Any]) -> str:
    """Текст чанка (``""`` для отсутствующего/нестрокового)."""
    value = record.get("text")
    return value if isinstance(value, str) else ""


def _has_table(doc: _DocChunks) -> bool:
    """Есть ли в документе табличные чанки (``block_type == "table"``)."""
    return any(record.get("block_type") == "table" for record in doc.chunks)


def _is_table_only(doc: _DocChunks) -> bool:
    """Все ли чанки документа табличные (профиль ``table_only_document``).

    Пустой документ профилем не считается: отсутствие чанков уже обработано
    отказом ``chunks_missing``. Чанк без ``block_type`` также ломает профиль —
    доказать «только таблицы» нельзя.
    """
    return bool(doc.chunks) and all(
        record.get("block_type") == "table" for record in doc.chunks
    )


def _section_parents(doc: _DocChunks) -> frozenset[str]:
    """Родительские секции документа (без документной единицы ``doc_<id>``)."""
    document_unit = f"{_DOC_PARENT_PREFIX}{doc.document_id}"
    return frozenset(
        parent
        for parent in (_chunk_parent(record) for record in doc.chunks)
        if parent is not None and parent != document_unit
    )


def _parent_text(doc: _DocChunks, parent_ids: Sequence[str | None]) -> str:
    """Конкатенация чанков родителей в каноническом порядке (ТЗ §2).

    * любой ``None`` — документная единица: **все** чанки документа по
      ``sequence`` (смешение с секциями запрещено схемой);
    * иначе для каждого родителя — чанки по ``chunk_order`` (при равенстве —
      ``sequence``); порядок родителей — по первому ``sequence`` чанка, затем
      по ``parent_id``. Разделитель — ``"\\n"``.
    """
    if any(parent is None for parent in parent_ids):
        ordered = sorted(
            doc.chunks,
            key=lambda record: (
                _as_int(record.get("sequence")),
                _as_int(record.get("chunk_order")),
            ),
        )
        return "\n".join(_chunk_text(record) for record in ordered)

    def first_sequence(parent: str) -> tuple[int, str]:
        sequences = [
            _as_int(record.get("sequence"))
            for record in doc.chunks
            if _chunk_parent(record) == parent
        ]
        return (min(sequences) if sequences else 1 << 30, parent)

    parts: list[str] = []
    for parent in sorted(parent_ids, key=first_sequence):
        chunks = [
            record
            for record in doc.chunks
            if _chunk_parent(record) == parent
        ]
        chunks.sort(
            key=lambda record: (
                _as_int(record.get("chunk_order")),
                _as_int(record.get("sequence")),
            )
        )
        parts.extend(_chunk_text(record) for record in chunks)
    return "\n".join(parts)


def _load_meta(extracted_dir: Path, document_id: str) -> Mapping[str, Any] | None:
    """``extracted/<id>.meta.json`` или ``None`` (нет/битый/не объект)."""
    path = Path(extracted_dir) / f"{document_id}.meta.json"
    if not path.is_file():
        return None
    try:
        payload = read_json(path)
    except EvalDataError:
        return None
    return payload if isinstance(payload, Mapping) else None


def _content_group(meta: Mapping[str, Any]) -> str | None:
    """``content_group`` документа — его ``markdown_sha256`` (RISK-13).

    ``extract`` E2-T2 пишет ``content_group = markdown_sha256``. Если хеш
    выгрузки отсутствует (старый артефакт), группа неизвестна (``None``) и
    кросс-документные Jaccard-пары не пропускаются: доказать идентичность
    содержания нельзя.
    """
    value = meta.get("markdown_sha256")
    if isinstance(value, str) and value.strip():
        return value
    return None


def _load_doc_chunks(chunks_dir: Path, document_id: str) -> _DocChunks | None:
    """Артефакт чанков документа: ``recursive``, затем ``token``.

    Конфиг выбирается по первому **непустому** артефакту: пустой ``recursive``
    не должен маскировать валидный ``token``. Отсутствие/битый JSON/не
    объект — ``None``: вызывающий фиксирует отказ ``chunks_missing``, а не
    падает (REQ-16).
    """
    base = Path(chunks_dir)
    empty: _DocChunks | None = None
    for chunker in _CHUNKER_ORDER:
        path = base / f"{document_id}.{chunker}.json"
        if not path.is_file():
            continue
        try:
            payload = read_json(path)
        except EvalDataError:
            continue
        if not isinstance(payload, Mapping):
            continue
        records = payload.get("chunks")
        if isinstance(records, str) or not isinstance(records, Sequence):
            empty = _DocChunks(document_id, chunker, ())
            continue
        document = _DocChunks(
            document_id,
            chunker,
            tuple(dict(record) for record in records if isinstance(record, Mapping)),
        )
        if document.chunks:
            return document
        empty = document
    return empty


def _manifest_documents(manifest: object) -> dict[str, Mapping[str, Any]]:
    """``document_id → запись манифеста`` (порядок не важен, ключи уникальны).

    Raises:
        EvalDataError: манифест не объект, нет ``documents`` или у записи нет
            ``document_id``.
    """
    if not isinstance(manifest, Mapping):
        raise EvalDataError("manifest must be an object")
    documents = manifest.get("documents")
    if isinstance(documents, str) or not isinstance(documents, Sequence):
        raise EvalDataError("manifest must contain a documents list")
    result: dict[str, Mapping[str, Any]] = {}
    for record in documents:
        if not isinstance(record, Mapping):
            raise EvalDataError("manifest documents must be objects")
        document_id = record.get("document_id")
        if not isinstance(document_id, str) or not document_id.strip():
            raise EvalDataError("manifest document is missing 'document_id'")
        result[document_id] = record
    return result


def load_profile(
    path: Path,
    *,
    document_ids: Collection[str] | None = None,
) -> Mapping[str, DocumentProfile]:
    """Читает и строго валидирует ``labels_profile.json`` (явные профили).

    Формат::

        {"schema_version": 1,
         "documents": [
           {"document_id": "…", "targets": {"text": 4, "table": 1,
                                            "multi_section": 0},
            "reason_code": "no_cross_section_answer"}
         ]}

    Args:
        path: JSON-файл профиля.
        document_ids: известные ``document_id`` (обычно из манифеста); если
            передан, незнакомый идентификатор — ошибка. ``None`` — структурная
            проверка без сверки с корпусом (сверку выполняет
            :func:`validate_labels`).

    Returns:
        Неизменяемое отображение ``document_id → DocumentProfile``.

    Raises:
        EvalDataError: файл отсутствует/не читается/не JSON.
        ValueError: нарушена схема профиля (версия, дубль или неизвестный
            ``document_id``, неизвестный тип вопроса, отрицательное значение,
            неверная сумма, пустой/невалидный ``reason_code``).
    """
    payload = read_json(Path(path))
    if not isinstance(payload, Mapping):
        raise ValueError("profile must be a JSON object")
    schema_version = payload.get("schema_version")
    if schema_version != PROFILE_SCHEMA_VERSION:
        raise ValueError(
            "profile schema_version must be "
            f"{PROFILE_SCHEMA_VERSION} (got {schema_version!r})"
        )
    records = payload.get("documents")
    if isinstance(records, str) or not isinstance(records, Sequence):
        raise ValueError("profile must contain a documents list")
    known = None if document_ids is None else set(document_ids)
    profiles: dict[str, DocumentProfile] = {}
    for position, record in enumerate(records, start=1):
        if not isinstance(record, Mapping):
            raise ValueError(f"profile document #{position} must be an object")
        document_id = record.get("document_id")
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError(
                f"profile document #{position} is missing 'document_id'"
            )
        document_id = document_id.strip()
        if document_id in profiles:
            raise ValueError(f"duplicate document_id in profile: {document_id}")
        if known is not None and document_id not in known:
            raise ValueError(
                f"profile document_id {document_id!r} is not in the manifest"
            )
        targets = record.get("targets")
        if not isinstance(targets, Mapping):
            raise ValueError(
                f"profile document {document_id!r} is missing 'targets'"
            )
        reason_code = record.get("reason_code")
        if not isinstance(reason_code, str) or not reason_code.strip():
            raise ValueError(
                f"profile document {document_id!r} has empty 'reason_code'"
            )
        # Остальные инварианты (типы ключей/значений, сумма, формат кода)
        # проверяет конструктор DocumentProfile — единая точка правды.
        profiles[document_id] = DocumentProfile(
            document_id=document_id,
            targets=targets,
            reason_code=reason_code.strip(),
        )
    return MappingProxyType(profiles)


def _normalized_tokens(text: str) -> frozenset[str]:
    """Уникальные нормализованные whitespace-токены (как в ``eval.text``)."""
    return frozenset(normalize(text).split())


def _jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    """Jaccard двух множеств; пустое объединение — ``0.0``."""
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def _sort_key(item: Label | Mapping[str, Any], index: int) -> tuple[str, str, int]:
    """Ключ стабильного порядка валидации: ``(document_id, question_id, index)``."""
    if isinstance(item, Label):
        return (item.document_id, item.question_id, index)
    document_id = item.get("document_id")
    question_id = item.get("question_id")
    return (
        document_id if isinstance(document_id, str) else "",
        question_id if isinstance(question_id, str) else "",
        index,
    )


def _question_id_of(row: Mapping[str, Any], index: int) -> str:
    """``question_id`` для отчёта или позиционный маркер ``<row N>``."""
    value = row.get("question_id")
    if isinstance(value, str) and value.strip():
        return value
    return f"<row {index + 1}>"


def validate_labels(
    labels: Iterable[Label | Mapping[str, Any]],
    manifest: Mapping[str, Any],
    extracted_dir: Path,
    chunks_dir: Path,
    *,
    strict: bool = True,
    target_per_document: int = TARGET_PER_DOCUMENT,
    profile: Mapping[str, DocumentProfile] | None = None,
) -> ValidationReport:
    """Проверяет эталоны против манифеста, выгрузки и чанков (REQ-4/REQ-5).

    ``source_sha256`` эталона сверяется с ``meta["markdown_sha256"]``: sha256
    выгруженного Markdown — артефакта, по которому размечались вопросы. Только
    для старых артефактов без ``markdown_sha256`` используется
    ``meta["source_sha256"]`` (причина ``source_sha256_fallback`` в
    ``degraded_reasons``). Jaccard между вопросами разных документов
    считается лишь при разном ``content_group``
    (= ``meta["markdown_sha256"]``): одинаковый Markdown (RISK-13) допускает
    похожие вопросы, такие пары учитываются в
    :attr:`ValidationReport.skipped_cross_group_pairs`.

    Документ, у которого **все** чанки табличные, получает профиль
    ``table_only_document`` (B-E8): цель распределения —
    ``target_per_document`` вопросов ``table`` без ``text``/``multi_section``;
    обычные подстановки для него не применяются.

    Явный ``profile`` (:class:`DocumentProfile`) применяется после
    автоматических подстановок и заменяет цели документа (приоритет
    ``table_only_document`` > ``profile_override`` > подстановки); документы
    вне профиля валидируются по прежним правилам.

    Args:
        labels: :class:`Label` или сырые строки ``labels.jsonl``. Вход не
            мутируется; результат — новые объекты.
        manifest: ``manifest.json`` E2-T1 (``documents`` обязателен).
        extracted_dir: каталог ``extracted/`` (``<id>.meta.json``).
        chunks_dir: каталог ``chunks/`` (``<id>.recursive.json`` или ``token``).
        strict: ``True`` — требовать ровно ``target_per_document × ok_documents``
            принятых; ``False`` — только отчёт о недоборе.
        target_per_document: целевое число вопросов на документ (REQ-4 = 5).
        profile: явные профили из :func:`load_profile`; ``None`` — без профиля.

    Returns:
        :class:`ValidationReport`; отклонённые строки перечислены с причиной.

    Raises:
        TypeError: элемент ``labels`` не :class:`Label`/mapping,
            ``target_per_document`` не int, ``profile`` не mapping или его
            значение не :class:`DocumentProfile`.
        ValueError: ``target_per_document <= 0``; ``profile`` содержит
            ``document_id`` вне манифеста, расходится с ключом или суммой
            ``target_per_document``.
        EvalDataError: манифест не содержит корректного ``documents``.
    """
    if not isinstance(strict, bool):
        raise TypeError("strict must be a bool")
    if (
        isinstance(target_per_document, bool)
        or not isinstance(target_per_document, int)
    ):
        raise TypeError("target_per_document must be int")
    if target_per_document <= 0:
        raise ValueError("target_per_document must be positive")

    documents = _manifest_documents(manifest)
    if profile is not None:
        if not isinstance(profile, Mapping):
            raise TypeError("profile must be a mapping or None")
        for document_id, document_profile in profile.items():
            if not isinstance(document_profile, DocumentProfile):
                raise TypeError(
                    "profile values must be DocumentProfile; "
                    f"got {type(document_profile).__name__}"
                )
            if document_profile.document_id != document_id:
                raise ValueError(
                    f"profile key {document_id!r} does not match "
                    f"document_id {document_profile.document_id!r}"
                )
            if document_id not in documents:
                raise ValueError(
                    f"profile document_id {document_id!r} is not in the manifest"
                )
            total = sum(document_profile.targets.values())
            if total != target_per_document:
                raise ValueError(
                    f"profile targets for {document_id!r} sum to {total}, "
                    f"expected {target_per_document}"
                )
    extracted = Path(extracted_dir)
    chunks_root = Path(chunks_dir)

    meta_cache: dict[str, Mapping[str, Any] | None] = {}

    def meta_for(document_id: str) -> Mapping[str, Any] | None:
        if document_id not in meta_cache:
            meta_cache[document_id] = _load_meta(extracted, document_id)
        return meta_cache[document_id]

    ok_documents = sum(
        1
        for document_id in documents
        if (meta := meta_for(document_id)) is not None
        and meta.get("status") == "ok"
    )

    entries: list[tuple[int, Label | Mapping[str, Any]]] = []
    for index, item in enumerate(labels):
        if not isinstance(item, (Label, Mapping)):
            raise TypeError(
                "labels must contain Label or mapping; "
                f"got {type(item).__name__}"
            )
        entries.append((index, item))
    entries.sort(key=lambda entry: _sort_key(entry[1], entry[0]))

    chunks_cache: dict[str, _DocChunks | None] = {}

    def chunks_for(document_id: str) -> _DocChunks | None:
        if document_id not in chunks_cache:
            chunks_cache[document_id] = _load_doc_chunks(
                chunks_root, document_id
            )
        return chunks_cache[document_id]

    rejected: list[RejectedLabel] = []
    accepted: list[tuple[Label, frozenset[str]]] = []
    seen_ids: set[str] = set()
    accepted_questions: list[
        tuple[str, str, str | None, frozenset[str]]
    ] = []
    degraded: list[str] = []
    fallback_noted: set[str] = set()
    skipped_cross_group_pairs = 0

    for index, item in entries:
        row = label_to_row(item) if isinstance(item, Label) else item
        question_id = _question_id_of(row, index)

        problem = schema_problem(row)
        if problem is not None:
            rejected.append(
                RejectedLabel(question_id, "schema", problem)
            )
            continue

        if question_id in seen_ids:
            rejected.append(
                RejectedLabel(
                    question_id,
                    "duplicate_question_id",
                    "question_id already appears earlier in the batch",
                )
            )
            continue
        seen_ids.add(question_id)

        label = label_from_row(row, index=index)
        document_id = label.document_id
        if document_id not in documents:
            rejected.append(
                RejectedLabel(
                    question_id,
                    "document_unknown",
                    f"document_id {document_id!r} is not in the manifest",
                )
            )
            continue

        meta = meta_for(document_id)
        if meta is None:
            rejected.append(
                RejectedLabel(
                    question_id,
                    "document_not_ok",
                    "extracted meta.json is missing for the document",
                )
            )
            continue
        if meta.get("status") != "ok":
            rejected.append(
                RejectedLabel(
                    question_id,
                    "document_not_ok",
                    f"meta.status is {str(meta.get('status'))!r}",
                )
            )
            continue

        if label.judge_verdict != "accept":
            rejected.append(
                RejectedLabel(
                    question_id,
                    "judge_verdict",
                    f"judge_verdict is {label.judge_verdict!r}, expected 'accept'",
                )
            )
            continue

        markdown_sha = meta.get("markdown_sha256")
        has_markdown_sha = (
            isinstance(markdown_sha, str) and bool(markdown_sha.strip())
        )
        if has_markdown_sha:
            expected_sha = markdown_sha
            expected_field = "markdown_sha256"
        else:
            # Старые артефакты без sha256 выгрузки: провенанс по исходному
            # файлу, но это деградация, а не молчаливая подмена контракта.
            expected_sha = meta.get("source_sha256")
            expected_field = "source_sha256 (markdown_sha256 missing)"
            if document_id not in fallback_noted:
                fallback_noted.add(document_id)
                degraded.append(
                    f"source_sha256_fallback: {document_id} "
                    "(markdown_sha256 missing)"
                )
        if expected_sha != label.source_sha256:
            rejected.append(
                RejectedLabel(
                    question_id,
                    "source_sha256_mismatch",
                    f"source_sha256 differs from extracted {expected_field}",
                )
            )
            continue

        doc_chunks = chunks_for(document_id)
        if doc_chunks is None or not doc_chunks.chunks:
            rejected.append(
                RejectedLabel(
                    question_id,
                    "chunks_missing",
                    f"chunks/{document_id}.recursive.json (or token) is missing or empty",
                )
            )
            continue

        available_parents = {
            parent
            for parent in (_chunk_parent(record) for record in doc_chunks.chunks)
            if parent is not None
        }
        missing_parents = [
            parent
            for parent in label.parent_ids
            if parent is not None and parent not in available_parents
        ]
        if missing_parents:
            rejected.append(
                RejectedLabel(
                    question_id,
                    "parent_unknown",
                    "parent_id not found in document chunks: "
                    + ", ".join(sorted(missing_parents)),
                )
            )
            continue

        parent_text = _parent_text(doc_chunks, label.parent_ids)
        if not contains_normalized(parent_text, label.answer_span):
            rejected.append(
                RejectedLabel(
                    question_id,
                    "span_not_found",
                    "answer_span is not a substring of the parent text "
                    f"({doc_chunks.chunker})",
                )
            )
            continue

        tokens = _normalized_tokens(label.question)
        content_group = _content_group(meta)
        best_similarity = 0.0
        best_question_id = ""
        for other_id, other_document, other_group, other_tokens in (
            accepted_questions
        ):
            if (
                other_document != document_id
                and content_group is not None
                and content_group == other_group
            ):
                # RISK-13: одинаковый Markdown — вопросы могут совпадать.
                skipped_cross_group_pairs += 1
                continue
            similarity = _jaccard(tokens, other_tokens)
            if similarity > best_similarity:
                best_similarity = similarity
                best_question_id = other_id
        if best_similarity >= JACCARD_THRESHOLD:
            rejected.append(
                RejectedLabel(
                    question_id,
                    "duplicate_question",
                    f"jaccard={best_similarity:.3f} with {best_question_id!r}",
                )
            )
            continue

        span_tokens = _normalized_tokens(label.answer_span)
        span_in_question = (
            len(span_tokens & tokens) / len(span_tokens) if span_tokens else 0.0
        )
        if span_in_question >= TRIVIAL_SHARE_THRESHOLD:
            rejected.append(
                RejectedLabel(
                    question_id,
                    "trivial_answer",
                    f"answer_span token share in question is "
                    f"{span_in_question:.2f} (threshold {TRIVIAL_SHARE_THRESHOLD:.2f})",
                )
            )
            continue

        accepted.append((label, tokens))
        accepted_questions.append(
            (question_id, document_id, content_group, tokens)
        )

    by_document: dict[str, list[tuple[Label, frozenset[str]]]] = {}
    for label, tokens in accepted:
        by_document.setdefault(label.document_id, []).append((label, tokens))

    final: list[Label] = []
    for document_id in sorted(by_document):
        doc_entries = sorted(
            by_document[document_id], key=lambda pair: pair[0].question_id
        )
        if len(doc_entries) > target_per_document:
            rejected.extend(
                RejectedLabel(
                    label.question_id,
                    "too_many_questions",
                    f"document {document_id!r} has {len(doc_entries)} questions "
                    f"(max {target_per_document})",
                )
                for label, _ in doc_entries[target_per_document:]
            )
            doc_entries = doc_entries[:target_per_document]
        elif len(doc_entries) < target_per_document:
            degraded.append(
                f"doc_underrun: {document_id} has {len(doc_entries)} of "
                f"{target_per_document}"
            )

        doc_chunks = chunks_for(document_id)
        table_only = doc_chunks is not None and _is_table_only(doc_chunks)
        document_profile = (
            None if profile is None else profile.get(document_id)
        )
        if table_only:
            # B-E8: табличный документ без прозы — 5 вопросов типа ``table``.
            # Профиль приоритетнее обычных подстановок ``table→text`` и
            # ``multi_section→text``: они дали бы невыполнимую цель.
            effective: dict[str, int] = {
                question_type: 0 for question_type in QUESTION_TYPES
            }
            effective["table"] = target_per_document
            degraded.append(f"table_only_document: {document_id}")
        elif document_profile is not None:
            # Явный профиль (аудируемый файл): заменяет эффективные цели
            # документа и вытесняет автоматические подстановки — иначе
            # ``degraded_reasons`` противоречили бы принятому распределению.
            effective = {
                question_type: document_profile.targets.get(question_type, 0)
                for question_type in QUESTION_TYPES
            }
            degraded.append(document_profile.as_degraded_reason())
        else:
            effective = dict(TARGET_TYPE_DISTRIBUTION)
            if doc_chunks is not None and not _has_table(doc_chunks):
                effective["table"] = 0
                effective["text"] += 1
                degraded.append(
                    f"type_substitution: {document_id}: table->text "
                    "(no table chunks)"
                )
            if doc_chunks is not None and len(_section_parents(doc_chunks)) < 2:
                effective["multi_section"] = 0
                effective["text"] += 1
                degraded.append(
                    f"type_substitution: {document_id}: multi_section->text "
                    "(fewer than 2 parent sections)"
                )

        kept: list[tuple[Label, frozenset[str]]] = []
        for question_type in QUESTION_TYPES:
            group = [
                pair
                for pair in doc_entries
                if pair[0].question_type == question_type
            ]
            allowed = effective[question_type]
            if len(group) > allowed:
                rejected.extend(
                    RejectedLabel(
                        label.question_id,
                        "type_distribution",
                        f"document {document_id!r}: expected at most {allowed} "
                        f"{question_type}, got {len(group)}",
                    )
                    for label, _ in group[allowed:]
                )
                group = group[:allowed]
            elif len(group) < allowed and not table_only:
                # Недобор профильного ``table`` уже выражен ``doc_underrun``
                # (B-E8: degraded_reasons ровно ``table_only_document``).
                degraded.append(
                    f"type_deficit: {document_id}: {question_type} expected "
                    f"{allowed} got {len(group)}"
                )
            kept.extend(group)
        final.extend(
            label
            for label, _ in sorted(kept, key=lambda pair: pair[0].question_id)
        )

    distribution_ok = not any(
        reason.startswith("type_deficit") for reason in degraded
    )

    labelled_documents = {label.document_id for label in final}
    ok_ids = {
        document_id
        for document_id in documents
        if (meta := meta_for(document_id)) is not None
        and meta.get("status") == "ok"
    }
    missing_documents = sorted(ok_ids - labelled_documents)
    if missing_documents:
        degraded.append(
            f"missing_documents: {len(missing_documents)} of {len(ok_ids)} "
            f"({', '.join(missing_documents)})"
        )

    per_document: dict[str, int] = {}
    for label in final:
        per_document[label.document_id] = (
            per_document.get(label.document_id, 0) + 1
        )

    # RISK-13: сколько ok-документов приходится на каждую группу контента.
    content_groups: dict[str, int] = {}
    for document_id in sorted(ok_ids):
        group = _content_group(meta_for(document_id) or {})
        if group is not None:
            content_groups[group] = content_groups.get(group, 0) + 1

    accepted_labels = tuple(
        sorted(final, key=lambda label: (label.document_id, label.question_id))
    )
    return ValidationReport(
        accepted=accepted_labels,
        rejected=tuple(rejected),
        strict=strict,
        ok_documents=ok_documents,
        documents_with_labels=len(per_document),
        expected_per_document=target_per_document,
        per_document=per_document,
        degraded_reasons=tuple(degraded),
        distribution_ok=distribution_ok,
        content_groups=content_groups,
        skipped_cross_group_pairs=skipped_cross_group_pairs,
    )


def write_validation_outputs(
    out_dir: Path, report: ValidationReport
) -> tuple[Path, Path]:
    """Пишет ``labels.jsonl`` и ``labels_rejected.jsonl`` в ``out_dir``.

    Принятые строки идут в стабильном порядке ``(document_id, question_id)``;
    отклонённые — в порядке проверки (детерминирован). Оба файла создаются
    всегда, даже пустыми: отсутствие артефакта не должно выглядеть как
    «валидация не запускалась».

    Args:
        out_dir: каталог данных (``eval/datasets/local``).
        report: результат :func:`validate_labels`.

    Returns:
        Пути ``(labels.jsonl, labels_rejected.jsonl)``.

    Raises:
        TypeError: ``report`` не :class:`ValidationReport`.
        EvalDataError: запись не удалась/строка несериализуема.
    """
    if not isinstance(report, ValidationReport):
        raise TypeError("report must be ValidationReport")
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    labels_path = target / LABELS_FILE
    rejected_path = target / REJECTED_FILE
    write_labels(labels_path, report.accepted)
    write_jsonl(
        rejected_path, [row.to_row() for row in report.rejected]
    )
    return labels_path, rejected_path
