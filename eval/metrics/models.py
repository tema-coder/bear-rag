"""Входные модели метрик retrieval и parent (REQ-8, REQ-9, ADR-008).

Модели — **чистые снимки данных**: ни I/O, ни ссылок на Qdrant/поиск. Харнесс
E3 конвертирует ``SearchHit``/payload точки в :class:`Hit` и
:class:`CorpusChunk` на границе, дальше работают только эти объекты.

Все dataclass-ы ``frozen`` и ``slots``: изменить хит или эталон можно только
создав новый объект (AGENTS.md п.7). Идентификаторы и ``parent_id``
нормализуются на создании: пустая строка ``parent_id`` — это документная
единица (``None``), как и ``null`` в payload (схема ``PAYLOAD_KEYS``).

Семантика эталона (ТЗ §2, ADR-008):

* **эталонная единица** — пара ``(document_id, parent_id)``;
* ``parent_id is None`` — **весь документ**, а не «документ без заголовков»:
  единица покрывает любой чанк документа (:meth:`GoldUnit.covers`);
* :class:`GoldQuestion.units` — дедуплицированный кортеж единиц вопроса,
  порядок ``parent_ids`` сохраняется (важен для разбора ошибок).

Семантика «документ целиком» применяется **везде**: релевантность хита
(:func:`eval.metrics.retrieval.is_relevant`), знаменатель ``N_rel``
(:meth:`CorpusIndex.n_relevant`) и ParentRecall
(:func:`eval.metrics.parent.parent_recall_at_k`) используют один предикат
:meth:`GoldUnit.covers`; иначе документная единица давала бы ``N_rel``
больше числа реально релевантных чанков и занижала nDCG.

``rank`` хита — **1-based** позиция в выдаче: ``MRR = 1/rank`` из ТЗ
определён только для положительного ранга. ``SearchResult.hits`` — кортеж,
отсортированный по ``score``, поэтому харнесс ставит ``rank = index + 1``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from eval.errors import EvalDataError

__all__ = [
    "CorpusChunk",
    "CorpusIndex",
    "GoldQuestion",
    "GoldUnit",
    "Hit",
    "ordered_hits",
    "top_k_hits",
    "validate_k",
]


def _require_id(value: object, name: str) -> str:
    """Идентификатор — непустая строка; возвращается без изменения.

    ``strip`` используется только для проверки: пробельные идентификаторы
    считаются ошибкой данных, а не молча «исправляются».
    """
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str; got {type(value).__name__}")
    if not value.strip():
        raise EvalDataError(f"{name} must be a non-empty string")
    return value


def _normalize_parent_id(value: object) -> str | None:
    """``parent_id`` → ``str | None`` (``null``/пустая строка → ``None``)."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(
            f"parent_id must be str or None; got {type(value).__name__}"
        )
    text = value.strip()
    return text or None


def _require_non_negative_int(value: object, name: str) -> int:
    """Целый неотрицательный индекс (``sequence``/``chunk_order``)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int; got {type(value).__name__}")
    if value < 0:
        raise EvalDataError(f"{name} must be non-negative; got {value}")
    return value


def validate_k(k: object) -> int:
    """Проверяет ``k`` — положительное целое (REQ-8/REQ-9).

    Raises:
        TypeError: ``k`` не ``int`` или ``bool``.
        ValueError: ``k <= 0``.
    """
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError(f"k must be int; got {type(k).__name__}")
    if k <= 0:
        raise ValueError(f"k must be positive; got {k}")
    return k


@dataclass(frozen=True, slots=True)
class GoldUnit:
    """Эталонная единица ``(document_id, parent_id)`` (ТЗ §2).

    ``parent_id is None`` означает **весь документ** (документ без заголовков
    либо единица «документ целиком»), а не «чанки без ``parent_id``».
    """

    document_id: str
    parent_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "document_id", _require_id(self.document_id, "document_id")
        )
        object.__setattr__(self, "parent_id", _normalize_parent_id(self.parent_id))

    def as_tuple(self) -> tuple[str, str | None]:
        """Пара для сериализации в отчёт/CSV."""
        return (self.document_id, self.parent_id)

    def covers(self, other: "GoldUnit") -> bool:
        """Покрывает ли эта единица ``other`` (ТЗ §2, REQ-8/REQ-9).

        Документная единица ``(document_id, None)`` означает «весь документ»
        и покрывает **любой** чанк этого документа, в том числе чанки секций.
        Единица секции покрывает только чанки с тем же ``parent_id``.
        Предикат общий для ``is_relevant``, ``N_rel`` и ParentRecall.

        Raises:
            TypeError: ``other`` не :class:`GoldUnit`.
        """
        if not isinstance(other, GoldUnit):
            raise TypeError(
                f"other must be GoldUnit; got {type(other).__name__}"
            )
        if self.document_id != other.document_id:
            return False
        return self.parent_id is None or self.parent_id == other.parent_id


@dataclass(frozen=True, slots=True)
class GoldQuestion:
    """Эталонный вопрос: документ, родительские единицы и answer span (REQ-4).

    ``parent_ids`` принимает ``None`` для документной единицы; пустые строки
    и дубликаты нормализуются. ``units`` считается один раз на создании и
    используется всеми метриками: без дедупликации ``multi_section`` с
    повторённым родителем давал бы долю больше 1.
    """

    question_id: str
    document_id: str
    parent_ids: tuple[str | None, ...]
    answer_span: str
    units: tuple[GoldUnit, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "question_id", _require_id(self.question_id, "question_id")
        )
        document_id = _require_id(self.document_id, "document_id")
        object.__setattr__(self, "document_id", document_id)
        if isinstance(self.parent_ids, (str, bytes)):
            raise TypeError("parent_ids must be a sequence, not a string")
        try:
            raw_parents = tuple(self.parent_ids)
        except TypeError as exc:
            raise TypeError("parent_ids must be a sequence") from exc
        parents = tuple(_normalize_parent_id(value) for value in raw_parents)
        if not parents:
            raise EvalDataError(
                f"question {self.question_id!r} has no gold parent units"
            )
        object.__setattr__(self, "parent_ids", parents)
        if not isinstance(self.answer_span, str):
            raise TypeError(
                "answer_span must be str; "
                f"got {type(self.answer_span).__name__}"
            )
        # dict.fromkeys — упорядоченная дедупликация; GoldUnit хешируем.
        units = tuple(
            dict.fromkeys(GoldUnit(document_id, parent_id) for parent_id in parents)
        )
        object.__setattr__(self, "units", units)


@dataclass(frozen=True, slots=True)
class Hit:
    """Нормированный хит выдачи (REQ-7, REQ-8).

    Attributes:
        chunk_id: id чанка (payload ``chunk_id``).
        document_id: документ чанка (payload ``document_id``).
        parent_id: родительский заголовок (payload ``parent_id``); ``None`` —
            документная единица.
        rank: **1-based** позиция в ранжировании; строго возрастает в порядке
            выдачи (проверяется :func:`ordered_hits`).
    """

    chunk_id: str
    document_id: str
    parent_id: str | None
    rank: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "chunk_id", _require_id(self.chunk_id, "chunk_id")
        )
        object.__setattr__(
            self, "document_id", _require_id(self.document_id, "document_id")
        )
        object.__setattr__(self, "parent_id", _normalize_parent_id(self.parent_id))
        if isinstance(self.rank, bool) or not isinstance(self.rank, int):
            raise TypeError(f"rank must be int; got {type(self.rank).__name__}")
        if self.rank < 1:
            raise EvalDataError(f"rank must be 1-based positive; got {self.rank}")

    @property
    def unit(self) -> GoldUnit:
        """Эталонная единица, к которой относится хит."""
        return GoldUnit(self.document_id, self.parent_id)


@dataclass(frozen=True, slots=True)
class CorpusChunk:
    """Чанк корпуса для сборки родителя и подсчёта ``N_rel`` (REQ-9).

    ``chunk_order`` — порядок внутри родительской секции, ``sequence`` —
    порядок внутри документа. Хранятся оба: для секции сортировка идёт по
    ``chunk_order``, для документной единицы — по ``sequence`` (ТЗ §2).
    """

    chunk_id: str
    document_id: str
    text: str
    parent_id: str | None = None
    chunk_order: int = 0
    sequence: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "chunk_id", _require_id(self.chunk_id, "chunk_id")
        )
        object.__setattr__(
            self, "document_id", _require_id(self.document_id, "document_id")
        )
        object.__setattr__(self, "parent_id", _normalize_parent_id(self.parent_id))
        if not isinstance(self.text, str):
            raise TypeError(f"text must be str; got {type(self.text).__name__}")
        object.__setattr__(
            self,
            "chunk_order",
            _require_non_negative_int(self.chunk_order, "chunk_order"),
        )
        object.__setattr__(
            self, "sequence", _require_non_negative_int(self.sequence, "sequence")
        )

    @property
    def unit(self) -> GoldUnit:
        """Собственная единица чанка (по его payload ``parent_id``)."""
        return GoldUnit(self.document_id, self.parent_id)

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "CorpusChunk":
        """Строит чанк из payload точки (``PAYLOAD_KEYS``, REQ-6).

        Читаются только ``chunk_id``, ``document_id``, ``text``,
        ``parent_id``, ``chunk_order``, ``sequence``. Отсутствующий
        ``chunk_order`` берётся равным ``sequence`` — так ведут себя чанки
        без заголовков, где порядок задаёт документ.

        Raises:
            TypeError: ``payload`` не mapping.
            EvalDataError: нет обязательного ключа или значение не того типа.
        """
        if not isinstance(payload, Mapping):
            raise TypeError(
                f"payload must be a Mapping; got {type(payload).__name__}"
            )
        try:
            chunk_id = payload["chunk_id"]
            document_id = payload["document_id"]
            text = payload["text"]
        except KeyError as exc:
            raise EvalDataError(
                f"payload is missing required key {exc.args[0]!r}"
            ) from exc
        sequence = _payload_int(payload, "sequence", default=0)
        chunk_order = _payload_int(payload, "chunk_order", default=sequence)
        return cls(
            chunk_id=chunk_id,
            document_id=document_id,
            text=text,
            parent_id=_normalize_parent_id(payload.get("parent_id")),
            chunk_order=chunk_order,
            sequence=sequence,
        )


def _payload_int(
    payload: Mapping[str, Any], key: str, *, default: int
) -> int:
    """Целое из payload; ``None``/отсутствие — ``default``."""
    value = payload.get(key)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise EvalDataError(
            f"payload[{key!r}] must be int; got {type(value).__name__}"
        )
    if value < 0:
        raise EvalDataError(f"payload[{key!r}] must be non-negative; got {value}")
    return value


@dataclass(frozen=True, slots=True)
class CorpusIndex:
    """Снимок корпуса для метрик (REQ-8 ``N_rel``, REQ-9 сборка родителя).

    Attributes:
        chunks_by_unit: единица → её чанки **в порядке сборки**: для секции
            по ``chunk_order``, для документной единицы ``(doc, None)`` — все
            чанки документа по ``sequence`` (ТЗ §2: «весь документ»).
            Документная единица присутствует для каждого документа, даже если
            у всех его чанков есть заголовок: иначе ``N_rel`` и сборка
            родителя для вопроса «документ целиком» были бы нулевыми.
        unit_by_chunk: ``chunk_id`` → собственная единица чанка (по payload).
            Карта согласована с ``chunks_by_unit``: каждый чанк, лежащий под
            документной единицей, сохраняет свою секционную единицу.

    ``chunks_by_unit`` в задаче описан как ``Mapping[GoldUnit, int]``; для
    сборки родителя нужны тексты и порядок, поэтому значением является
    кортеж :class:`CorpusChunk`, а число чанков — ``len(...)`` /
    :meth:`chunk_count`. Обе карты обёрнуты в ``MappingProxyType``: снимок
    нельзя изменить после создания (AGENTS.md п.7).

    ``N_rel`` считается не по ``chunks_by_unit``: документная единица
    содержит все чанки документа (нужно для :meth:`parent_text`), а под
    ``N_rel`` попадают **различные** чанки, чья собственная единица
    покрыта эталоном. Иначе вопрос ``(doc, None)`` + секция ``(doc, h_1)``
    учитывал бы чанки секции дважды.

    Порядок внутри единицы фиксирован при сборке, поэтому :func:`eval.metrics.
    parent.build_parent_text` не сортирует повторно и не зависит от порядка
    выдачи.
    """

    chunks_by_unit: Mapping[GoldUnit, tuple[CorpusChunk, ...]]
    unit_by_chunk: Mapping[str, GoldUnit]

    def __post_init__(self) -> None:
        if not isinstance(self.chunks_by_unit, Mapping):
            raise TypeError("chunks_by_unit must be a Mapping")
        if not isinstance(self.unit_by_chunk, Mapping):
            raise TypeError("unit_by_chunk must be a Mapping")
        chunk_map: dict[GoldUnit, tuple[CorpusChunk, ...]] = {}
        for unit, chunks in self.chunks_by_unit.items():
            if not isinstance(unit, GoldUnit):
                raise TypeError(
                    "chunks_by_unit keys must be GoldUnit; "
                    f"got {type(unit).__name__}"
                )
            try:
                items = tuple(chunks)
            except TypeError as exc:
                raise TypeError("chunks_by_unit values must be iterable") from exc
            for chunk in items:
                if not isinstance(chunk, CorpusChunk):
                    raise TypeError(
                        "chunks_by_unit values must contain CorpusChunk; "
                        f"got {type(chunk).__name__}"
                    )
                _validate_chunk_membership(unit, chunk)
            chunk_map[unit] = items
        unit_map: dict[str, GoldUnit] = {}
        for chunk_id, unit in self.unit_by_chunk.items():
            if not isinstance(unit, GoldUnit):
                raise TypeError(
                    "unit_by_chunk values must be GoldUnit; "
                    f"got {type(unit).__name__}"
                )
            unit_map[_require_id(chunk_id, "chunk_id")] = unit
        # Инвариант согласованности карт: каждый чанк из chunks_by_unit обязан
        # иметь собственную единицу в unit_by_chunk, и она должна совпадать с
        # payload-единицей чанка. Без этого N_rel и is_relevant разошлись бы.
        for unit, chunks in chunk_map.items():
            for chunk in chunks:
                own = unit_map.get(chunk.chunk_id)
                if own is None:
                    raise EvalDataError(
                        f"chunk {chunk.chunk_id!r} is missing from unit_by_chunk"
                    )
                if own != chunk.unit:
                    raise EvalDataError(
                        f"chunk {chunk.chunk_id!r} unit {own.as_tuple()!r} "
                        f"does not match payload unit {chunk.unit.as_tuple()!r}"
                    )
        object.__setattr__(self, "chunks_by_unit", MappingProxyType(chunk_map))
        object.__setattr__(self, "unit_by_chunk", MappingProxyType(unit_map))

    @classmethod
    def from_chunks(cls, chunks: Iterable[CorpusChunk]) -> "CorpusIndex":
        """Собирает индекс из чанков корпуса, сортируя их по правилам ТЗ.

        Raises:
            TypeError: элемент не :class:`CorpusChunk`.
            EvalDataError: ``chunk_id`` повторяется (данные неоднозначны).
        """
        document_chunks: dict[str, list[CorpusChunk]] = {}
        section_chunks: dict[GoldUnit, list[CorpusChunk]] = {}
        unit_by_chunk: dict[str, GoldUnit] = {}
        for chunk in chunks:
            if not isinstance(chunk, CorpusChunk):
                raise TypeError(
                    "chunks must contain CorpusChunk; "
                    f"got {type(chunk).__name__}"
                )
            if chunk.chunk_id in unit_by_chunk:
                raise EvalDataError(
                    f"duplicate chunk_id {chunk.chunk_id!r} in corpus"
                )
            unit_by_chunk[chunk.chunk_id] = chunk.unit
            document_chunks.setdefault(chunk.document_id, []).append(chunk)
            if chunk.parent_id is not None:
                section_chunks.setdefault(chunk.unit, []).append(chunk)

        chunks_by_unit: dict[GoldUnit, tuple[CorpusChunk, ...]] = {}
        # Документные единицы: все чанки документа по sequence (ТЗ §2).
        for document_id, items in document_chunks.items():
            ordered = tuple(
                sorted(
                    items,
                    key=lambda chunk: (
                        chunk.sequence,
                        chunk.chunk_order,
                        chunk.chunk_id,
                    ),
                )
            )
            chunks_by_unit[GoldUnit(document_id, None)] = ordered
        # Секции: по chunk_order внутри (document_id, parent_id).
        for unit, items in section_chunks.items():
            chunks_by_unit[unit] = tuple(
                sorted(
                    items,
                    key=lambda chunk: (
                        chunk.chunk_order,
                        chunk.sequence,
                        chunk.chunk_id,
                    ),
                )
            )
        return cls(chunks_by_unit=chunks_by_unit, unit_by_chunk=unit_by_chunk)

    @classmethod
    def from_payloads(
        cls, payloads: Iterable[Mapping[str, Any]]
    ) -> "CorpusIndex":
        """Индекс из payload-ов точек (удобно для харнесса E3)."""
        return cls.from_chunks(
            CorpusChunk.from_payload(payload) for payload in payloads
        )

    def chunks_of(self, unit: GoldUnit) -> tuple[CorpusChunk, ...]:
        """Чанки единицы в порядке сборки; пустой кортеж, если единицы нет."""
        return self.chunks_by_unit.get(unit, ())

    def chunk_count(self, unit: GoldUnit) -> int:
        """Число чанков единицы в индексе для сборки родителя (REQ-9).

        Для документной единицы это **все** чанки документа. Для ``N_rel``
        используйте :meth:`n_relevant`: там документная единица не должна
        дублировать чанки секций.
        """
        return len(self.chunks_of(unit))

    def n_relevant(self, units: Iterable[GoldUnit]) -> int:
        """``N_rel``: число различных чанков индекса, покрытых эталоном.

        Считаются чанки, чья **собственная** единица
        (:attr:`unit_by_chunk`) покрыта хотя бы одной единицей из ``units``
        по :meth:`GoldUnit.covers`. Это ровно тот предикат, которым
        :func:`eval.metrics.retrieval.is_relevant` проверяет хиты: документная
        единица покрывает все свои чанки (включая секционные), а секция —
        только свои. Пересечение единиц не даёт двойного счёта.

        Raises:
            TypeError: элемент ``units`` не :class:`GoldUnit`.
        """
        wanted = tuple(units)
        for unit in wanted:
            if not isinstance(unit, GoldUnit):
                raise TypeError(
                    "units must contain GoldUnit; "
                    f"got {type(unit).__name__}"
                )
        return sum(
            1
            for own in self.unit_by_chunk.values()
            if any(unit.covers(own) for unit in wanted)
        )

    def parent_text(self, unit: GoldUnit) -> str:
        """Конкатенация всех чанков единицы через ``"\\n"`` (REQ-9)."""
        return "\n".join(chunk.text for chunk in self.chunks_of(unit))

    def parent_texts(self, units: Iterable[GoldUnit]) -> dict[GoldUnit, str]:
        """Тексты родителей для набора единиц (новый ``dict``)."""
        return {unit: self.parent_text(unit) for unit in dict.fromkeys(units)}


def _validate_chunk_membership(unit: GoldUnit, chunk: CorpusChunk) -> None:
    """Чанк действительно принадлежит ключу карты.

    Для секции совпадение полное; для документной единицы достаточно того же
    ``document_id`` — под ней лежат все чанки документа, включая чанки секций.
    """
    if unit.parent_id is None:
        if chunk.document_id != unit.document_id:
            raise EvalDataError(
                "chunks_by_unit document unit contains a chunk of another document"
            )
        return
    if chunk.unit != unit:
        raise EvalDataError(
            "chunks_by_unit section contains a chunk of another unit"
        )


def ordered_hits(hits: Iterable[Hit]) -> tuple[Hit, ...]:
    """Снимок хитов в порядке выдачи с проверкой монотонности ``rank``.

    Харнесс передаёт хиты уже в порядке ранжирования; ``rank`` обязан строго
    возрастать. Нарушение — ошибка данных, а не «тихая» сортировка: иначе
    перепутанная выдача молча дала бы другие метрики (REQ-8).

    Args:
        hits: хиты в порядке ранжирования; вход не мутируется.

    Returns:
        Кортеж тех же объектов (копия последовательности).

    Raises:
        TypeError: элемент не :class:`Hit`.
        EvalDataError: ``rank`` не возрастает.
    """
    if isinstance(hits, (str, bytes)):
        raise TypeError("hits must be an iterable of Hit")
    try:
        items = tuple(hits)
    except TypeError as exc:
        raise TypeError("hits must be an iterable of Hit") from exc
    previous: int | None = None
    for hit in items:
        if not isinstance(hit, Hit):
            raise TypeError(
                f"hits must contain Hit; got {type(hit).__name__}"
            )
        if previous is not None and hit.rank <= previous:
            raise EvalDataError(
                "hits must be ordered by strictly increasing rank; "
                f"got {previous} then {hit.rank}"
            )
        previous = hit.rank
    return items


def top_k_hits(hits: Iterable[Hit], k: int) -> tuple[Hit, ...]:
    """Первые ``k`` хитов в порядке выдачи (с проверкой рангов)."""
    validate_k(k)
    return ordered_hits(hits)[:k]
