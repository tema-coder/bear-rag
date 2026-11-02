"""Метрики целостности парсинга и чанкинга (REQ-3, AC-3, G-2, G-5).

Слой 1 харнесса отвечает на вопрос «сколько содержимого документа дожило до
чанков и как устроены сами чанки». Все функции модуля — **чистые**:

* вход — :class:`IntegrityInput` (frozen dataclass): Markdown документа,
  кортеж :class:`~rag_parser.core.entities.Chunk` и лимит эмбеддера;
* выход — :class:`IntegrityMetrics` (frozen dataclass) либо ``dict`` из
  :func:`aggregate_integrity` для будущего ``integrity.csv`` (E2);
* входные объекты не мутируются: :class:`IntegrityInput` хранит **глубокую
  копию** чанков (текст и ``metadata``), ``sorted`` в перцентилях создаёт
  новый список, ``metadata`` только читается (AGENTS.md п.7).

Определения — ТЗ §2 REQ-3 и §2 «Определения метрик». Покрытие текста
считается по **множествам** нормализованных whitespace-токенов (G-5),
поэтому перекрытие чанков (``overlap=50``) не даёт двойного счёта и не
«добивает» потерянные слова. BPE здесь не используется: первый BPE-токен
вырезанного чанка кодируется без ведущего пробела и ложно «терялся» на
границе (``0.973`` вместо ``1.0`` на smoke). ``token_count``, перцентили
``p50/p95`` и ``overflow_share`` остаются на BPE — их значения сверяются с
прод-``count_tokens`` и лимитом эмбеддера.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from eval.text.normalize import contains_normalized, normalize
from eval.text.tokens import unique_tokens
from rag_parser.core.entities import Chunk

__all__ = [
    "IntegrityInput",
    "IntegrityMetrics",
    "aggregate_integrity",
    "atx_headers",
    "compute_integrity",
    "count_markdown_tables",
    "percentile_nearest_rank",
]

#: ATX-заголовок Markdown (REQ-3 п.2). ``[ \t]+`` вместо ``\s+``: ``\s``
#: захватывает перевод строки, и ``"#\nтекст"`` ложно считался бы заголовком.
_ATX_HEADER: Final[re.Pattern[str]] = re.compile(
    r"^#{1,6}[ \t]+(.+)$", re.MULTILINE
)

#: Строка-разделитель Markdown-таблицы (REQ-3 п.8, шаблон ТЗ).
#: ``[\s:|-]`` включает ``|``, поэтому одиночный ``|---`` без второго пайпа
#: разделителем не считается — как и в регулярном выражении ТЗ.
_TABLE_SEPARATOR: Final[re.Pattern[str]] = re.compile(
    r"^\s*\|?[\s:|-]+\|[\s:|-]*$"
)

#: ``parent_id`` реального заголовка (``h_1``, ``h_12``), а не ``doc_<uuid>``
#: — диагностика разрыва G-2 (маппер всегда подставляет ``doc_*``).
_HEADER_PARENT_ID: Final[re.Pattern[str]] = re.compile(r"^h_\d+$")

#: Доля, которая возвращается вместо деления на пустой знаменатель.
_EMPTY_DENOMINATOR_SHARE: Final[float] = 0.0


@dataclass(frozen=True, slots=True)
class IntegrityInput:
    """Иммутабельный снимок документа для метрик целостности (REQ-3).

    Attributes:
        markdown: распарсенный Markdown документа (источник истины).
        chunks: чанки документа в порядке прогона.
        embedding_max_tokens: лимит ``EMBEDDING_MAX_TOKENS`` для метрики
            переполнения (REQ-3 п.7).

    ``__post_init__`` проверяет типы и сохраняет **глубокую копию** каждого
    чанка: ``Chunk`` и его ``metadata`` изменяемы, поэтому последующая
    мутация объекта вызывающим не должна менять результат метрик. Исходная
    последовательность не удерживается и не меняется.
    """

    markdown: str
    chunks: tuple[Chunk, ...]
    embedding_max_tokens: int

    def __post_init__(self) -> None:
        if not isinstance(self.markdown, str):
            raise TypeError(
                f"markdown must be str; got {type(self.markdown).__name__}"
            )
        try:
            chunks = tuple(self.chunks)
        except TypeError as exc:
            raise TypeError("chunks must be an iterable of Chunk") from exc
        for chunk in chunks:
            if not isinstance(chunk, Chunk):
                raise TypeError(
                    "chunks must contain rag_parser.core.entities.Chunk; "
                    f"got {type(chunk).__name__}"
                )
        # Глубокая копия: защищает от мутации chunk.text/metadata после
        # создания снимка (Chunk — изменяемый dataclass).
        object.__setattr__(
            self, "chunks", tuple(copy.deepcopy(chunks))
        )
        max_tokens = self.embedding_max_tokens
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
            raise TypeError(
                "embedding_max_tokens must be int; "
                f"got {type(max_tokens).__name__}"
            )
        if max_tokens <= 0:
            raise ValueError(
                f"embedding_max_tokens must be positive; got {max_tokens}"
            )


@dataclass(frozen=True, slots=True)
class IntegrityMetrics:
    """Результат слоя 1 по одному документу (REQ-3, AC-3).

    Доли лежат в ``[0, 1]``; ``table_ratio`` — исключение: табличных чанков
    может быть больше, чем таблиц в Markdown (одна таблица разбита на
    несколько чанков), поэтому значение не обрезается сверху.
    ``chunks_total`` нужен для macro-агрегации и ``integrity.csv``.
    """

    text_coverage: float
    header_coverage: float
    parent_id_coverage: float
    header_parent_share: float
    empty_chunks_share: float
    duplicate_chunks_share: float
    chunk_tokens_p50: float
    chunk_tokens_p95: float
    overflow_share: float
    table_chunks: int
    markdown_tables: int
    table_ratio: float
    chunks_total: int


def atx_headers(markdown: str) -> tuple[str, ...]:
    """Тексты ATX-заголовков Markdown в порядке появления (REQ-3 п.2).

    Замыкающая последовательность ``#`` не отрезается: её убирает
    нормализация (``#`` → пробел), поэтому сравнение всё равно корректно.

    Args:
        markdown: Markdown документа.

    Returns:
        Кортеж текстов заголовков уровня 1–6; пустой кортеж — заголовков нет.

    Raises:
        TypeError: ``markdown`` не строка.
    """
    if not isinstance(markdown, str):
        raise TypeError(f"atx_headers() expects str; got {type(markdown).__name__}")
    return tuple(match.group(1).strip() for match in _ATX_HEADER.finditer(markdown))


def _is_table_separator(line: str) -> bool:
    """Строка — разделитель Markdown-таблицы (шаблон ТЗ + хотя бы один ``-``).

    Проверка ``"-" in line`` отсекает вырожденные строки из одних пробелов и
    пайпов (``" | "``), которые формально подходят под шаблон.
    """
    return "-" in line and bool(_TABLE_SEPARATOR.match(line))


def count_markdown_tables(markdown: str) -> int:
    """Число Markdown-таблиц в документе (REQ-3 п.8).

    Таблица — строка-разделитель, перед которой стоит строка-заголовок с
    ``|``. Повторная разделительная строка (две подряд) таблицей не считается,
    поэтому одна таблица не превращается в две.

    Args:
        markdown: Markdown документа.

    Returns:
        Число таблиц; ``0``, если таблиц нет (REQ-3: ``table_ratio → 0.0``).

    Raises:
        TypeError: ``markdown`` не строка.
    """
    if not isinstance(markdown, str):
        raise TypeError(
            f"count_markdown_tables() expects str; got {type(markdown).__name__}"
        )
    lines = markdown.splitlines()
    tables = 0
    for index in range(1, len(lines)):
        separator = lines[index]
        header = lines[index - 1]
        if not _is_table_separator(separator):
            continue
        if _is_table_separator(header) or "|" not in header:
            continue
        if not normalize(header):
            continue
        tables += 1
    return tables


def percentile_nearest_rank(
    values: Sequence[int], percentile: int
) -> float:
    """Перцентиль по методу nearest-rank, без numpy/scipy (REQ-3 п.6).

    ``rank = ceil(percentile / 100 * n)``, результат — ``sorted[rank - 1]``.
    Для ``[1, 2, 3, 4]``: ``p50 = 2.0`` (rank 2), ``p95 = 4.0`` (rank 4).
    Метод выбран потому, что он определён для любого ``n ≥ 1`` и не требует
    интерполяции: значения перцентиля всегда реальные размеры чанков.

    Args:
        values: размеры чанков (``token_count``); вход не мутируется.
        percentile: целое в ``[1, 100]``.

    Returns:
        Значение перцентиля; для пустой последовательности — ``0.0``.

    Raises:
        TypeError: ``values`` не последовательность целых или ``percentile``
            не ``int``.
        ValueError: ``percentile`` вне ``[1, 100]`` или размер отрицательный.
    """
    if isinstance(percentile, bool) or not isinstance(percentile, int):
        raise TypeError(
            f"percentile must be int; got {type(percentile).__name__}"
        )
    if not 1 <= percentile <= 100:
        raise ValueError(f"percentile must be in [1, 100]; got {percentile}")
    if isinstance(values, (str, bytes)):
        raise TypeError("values must be a sequence of ints")
    # Копия до сортировки: валидация типов не должна зависеть от сравнений
    # (``sorted`` на смеси int/str падает раньше и с невнятным сообщением).
    counts = list(values)  # новый список: вход не мутируется
    for value in counts:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(
                f"values must be ints; got {type(value).__name__}"
            )
        if value < 0:
            raise ValueError(f"values must be non-negative; got {value}")
    if not counts:
        return 0.0
    ordered = sorted(counts)
    # Целочисленный ceil: без плавающей арифметики и её краевых эффектов.
    rank = -(-percentile * len(ordered) // 100)
    index = min(max(rank, 1), len(ordered)) - 1
    return float(ordered[index])


def _share(numerator: int, denominator: int) -> float:
    """Доля ``numerator / denominator``; ``0.0`` при пустом знаменателе."""
    if denominator <= 0:
        return _EMPTY_DENOMINATOR_SHARE
    return numerator / denominator


def _metadata_value(chunk: Chunk, key: str) -> object | None:
    """Значение ``chunk.metadata[key]`` или ``None`` (только чтение)."""
    metadata = chunk.metadata
    if not isinstance(metadata, Mapping):
        return None
    return metadata.get(key)


def _parent_id(chunk: Chunk) -> str | None:
    """Непустой ``parent_id`` чанка или ``None`` (REQ-3 п.3, G-2)."""
    value = _metadata_value(chunk, "parent_id")
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _is_table_chunk(chunk: Chunk) -> bool:
    """Чанк помечен ``metadata["block_type"] == "table"`` (REQ-3 п.8)."""
    return _metadata_value(chunk, "block_type") == "table"


def _token_counts(chunks: Sequence[Chunk]) -> tuple[int, ...]:
    """Размеры чанков для p50/p95/overflow; вход не мутируется.

    Raises:
        ValueError: ``token_count`` отрицательный (битые данные E2).
        TypeError: ``token_count`` не ``int``.
    """
    counts: list[int] = []
    for chunk in chunks:
        count = chunk.token_count
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError(
                "chunk.token_count must be int; "
                f"got {type(count).__name__}"
            )
        if count < 0:
            raise ValueError(f"chunk.token_count must be non-negative; got {count}")
        counts.append(count)
    return tuple(counts)


def _union_unique_tokens(texts: Sequence[str]) -> frozenset[str]:
    """Объединение множеств whitespace-токенов нескольких текстов.

    ``frozenset`` иммутабелен; накопление идёт в локальной переменной, входные
    тексты не меняются. Именно объединение **множеств** делает ``text_coverage``
    устойчивым к перекрытию чанков (REQ-3 п.1, G-5).
    """
    union: frozenset[str] = frozenset()
    for text in texts:
        union = union | unique_tokens(text)
    return union


def compute_integrity(source: IntegrityInput) -> IntegrityMetrics:
    """Считает 8 метрик целостности по одному документу (REQ-3, AC-3).

    Args:
        source: иммутабельный снимок документа.

    Returns:
        :class:`IntegrityMetrics`; ``source`` не изменяется.

    Raises:
        TypeError: ``source`` не :class:`IntegrityInput` либо у чанка
            ``token_count`` не ``int``.
        ValueError: ``token_count`` отрицательный.
    """
    if not isinstance(source, IntegrityInput):
        raise TypeError(
            f"compute_integrity() expects IntegrityInput; got {type(source).__name__}"
        )
    chunks = source.chunks
    total = len(chunks)
    chunk_texts = tuple(chunk.text for chunk in chunks)

    # 1. Покрытие текста: |unique(markdown) ∩ ∪unique(chunk)| / |unique(markdown)|.
    # Токены — нормализованные слова (G-5), а не BPE: BPE-граница чанка
    # давала ложную потерю первого слова.
    markdown_tokens = unique_tokens(source.markdown)
    if markdown_tokens:
        covered = markdown_tokens & _union_unique_tokens(chunk_texts)
        text_coverage = len(covered) / len(markdown_tokens)
    else:
        # Пустой Markdown терять нечего: покрытие полное по определению.
        text_coverage = 1.0

    # 2. Покрытие заголовков: текст заголовка входит в текст хотя бы одного чанка.
    # Знаменатель — **все** ATX-заголовки (REQ-3 п.2): заголовок без
    # буквенно-цифрового содержимого («# ---») нормализуется в пустую строку и
    # не находится ни в одном чанке, поэтому считается непокрытым (0), а не
    # исключается из знаменателя.
    headers = atx_headers(source.markdown)
    found_headers = sum(
        1
        for header in headers
        if any(contains_normalized(text, header) for text in chunk_texts)
    )
    header_coverage = _share(found_headers, len(headers)) if headers else 1.0

    # 3–4. parent_id: прозрачность маппера и диагностика G-2.
    parent_ids = tuple(_parent_id(chunk) for chunk in chunks)
    parent_id_coverage = _share(
        sum(1 for parent_id in parent_ids if parent_id is not None), total
    )
    header_parent_share = _share(
        sum(
            1
            for parent_id in parent_ids
            if parent_id is not None and _HEADER_PARENT_ID.match(parent_id)
        ),
        total,
    )

    # 5–6. Пустые и дублирующиеся чанки — по нормализованному тексту.
    normalized_texts = tuple(normalize(text) for text in chunk_texts)
    empty_chunks_share = _share(
        sum(1 for text in normalized_texts if not text), total
    )
    duplicate_chunks_share = _share(
        total - len(set(normalized_texts)), total
    )

    # 7. Размер чанков и переполнение лимита эмбеддера.
    token_counts = _token_counts(chunks)
    overflow_share = _share(
        sum(1 for count in token_counts if count > source.embedding_max_tokens),
        total,
    )

    # 8. Таблицы: чанки против таблиц в Markdown.
    table_chunks = sum(1 for chunk in chunks if _is_table_chunk(chunk))
    markdown_tables = count_markdown_tables(source.markdown)
    table_ratio = (
        table_chunks / markdown_tables if markdown_tables else 0.0
    )

    return IntegrityMetrics(
        text_coverage=text_coverage,
        header_coverage=header_coverage,
        parent_id_coverage=parent_id_coverage,
        header_parent_share=header_parent_share,
        empty_chunks_share=empty_chunks_share,
        duplicate_chunks_share=duplicate_chunks_share,
        chunk_tokens_p50=percentile_nearest_rank(token_counts, 50),
        chunk_tokens_p95=percentile_nearest_rank(token_counts, 95),
        overflow_share=overflow_share,
        table_chunks=table_chunks,
        markdown_tables=markdown_tables,
        table_ratio=table_ratio,
        chunks_total=total,
    )


#: Поля, которые в :func:`aggregate_integrity` усредняются macro по документам.
_MACRO_FIELDS: Final[tuple[str, ...]] = (
    "text_coverage",
    "header_coverage",
    "parent_id_coverage",
    "header_parent_share",
    "empty_chunks_share",
    "duplicate_chunks_share",
    "chunk_tokens_p50",
    "chunk_tokens_p95",
    "overflow_share",
)


def aggregate_integrity(
    rows: Sequence[IntegrityMetrics], *, failed_documents: int = 0
) -> dict[str, float | int]:
    """Macro-агрегат слоя 1 по документам — строка ``integrity.csv`` (E2).

    Доли и перцентили усредняются **macro** (каждый документ — один голос,
    независимо от числа чанков). Счётчики ``table_chunks``/``markdown_tables``
    суммируются, а ``table_ratio`` пересчитывается по суммам (micro): средняя
    доля по документам скрывала бы документы с одной таблицей и сотней чанков.

    Args:
        rows: метрики успешно обработанных документов; вход не мутируется.
        failed_documents: число документов, для которых метрики не посчитаны
            (REQ-16: ошибка парсинга не обнуляет документ, а помечается).

    Returns:
        Плоский ``dict``: ``documents``, ``chunks_total``, ``failed_documents``,
        macro-поля из :data:`_MACRO_FIELDS`, суммы ``table_chunks`` и
        ``markdown_tables``, micro ``table_ratio``.

    Raises:
        TypeError: элемент ``rows`` не :class:`IntegrityMetrics` или
            ``failed_documents`` не ``int``.
        ValueError: ``failed_documents`` отрицательный.
    """
    metrics = tuple(rows)  # снимок: входная последовательность не удерживается
    if isinstance(failed_documents, bool) or not isinstance(failed_documents, int):
        raise TypeError(
            "failed_documents must be int; "
            f"got {type(failed_documents).__name__}"
        )
    if failed_documents < 0:
        raise ValueError(
            f"failed_documents must be non-negative; got {failed_documents}"
        )
    for row in metrics:
        if not isinstance(row, IntegrityMetrics):
            raise TypeError(
                "rows must contain IntegrityMetrics; "
                f"got {type(row).__name__}"
            )
    documents = len(metrics)
    aggregate: dict[str, float | int] = {
        "documents": documents,
        "chunks_total": sum(row.chunks_total for row in metrics),
        "failed_documents": failed_documents,
    }
    for name in _MACRO_FIELDS:
        total = sum(float(getattr(row, name)) for row in metrics)
        aggregate[name] = total / documents if documents else 0.0
    table_chunks = sum(row.table_chunks for row in metrics)
    markdown_tables = sum(row.markdown_tables for row in metrics)
    aggregate["table_chunks"] = table_chunks
    aggregate["markdown_tables"] = markdown_tables
    aggregate["table_ratio"] = (
        table_chunks / markdown_tables if markdown_tables else 0.0
    )
    return aggregate
