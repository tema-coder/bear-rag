"""Тесты метрик целостности (REQ-3, AC-3) — чистые функции, офлайн.

Проверяется ровно то, что требует ТЗ: покрытие токенов по множествам
(устойчиво к overlap), покрытие заголовков нормализованной подстрокой,
``parent_id``/диагностика G-2, пустые чанки и дубликаты, nearest-rank
перцентили, переполнение лимита эмбеддера, таблицы; плюс неизменяемость
входа и macro-агрегат для ``integrity.csv``.
"""

from __future__ import annotations

import copy
import uuid

import pytest

from eval.metrics.integrity import (
    IntegrityInput,
    IntegrityMetrics,
    aggregate_integrity,
    atx_headers,
    compute_integrity,
    count_markdown_tables,
    percentile_nearest_rank,
)
from eval.text.normalize import normalize
from eval.text.tokens import tokenize, unique_tokens
from rag_parser.core.entities import Chunk

_DOCUMENT_ID = uuid.UUID("00000000-0000-0000-0000-000000000001")

#: Слова фикстуры AC-3; ``cl100k_base`` кодирует каждое ровно одним токеном
#: в позиции середины текста, поэтому арифметика покрытия прозрачна.
_KEPT_WORDS: tuple[str, ...] = """
apple river window market orange summer winter mirror hammer needle bucket ribbon
camera planet meteor orbit rocket engine rabbit turtle north south east west upper
lower inner outer front back center iron carbon bean lion horse camel doctor teacher
miner castle tower square paper glass metal wood sweet bright dry warm table chair
floor roof wall door gate path road lane street city town country region district
county province border rock sand brick steel canvas chain spring hour minute second
night noon always never often simple kind wise patient green
""".split()

#: Потерянные 10 слов: 2 заголовка (4), выброшенный абзац (3), таблица (3).
_LOST_WORDS: tuple[str, ...] = (
    "stone",
    "bridge",
    "silver",
    "forest",
    "season",
    "month",
    "week",
    "amber",
    "today",
    "quiet",
)


_AC3_CHUNK_TEXTS: tuple[str, str] = (
    " ".join(_KEPT_WORDS[:45]),
    " ".join(_KEPT_WORDS[45:]),
)

_AC3_MARKDOWN = f"""# Stone bridge

{_AC3_CHUNK_TEXTS[0]}.

## Silver forest

season month week.

{_AC3_CHUNK_TEXTS[1]}.

| amber | today |
|---|---|
| quiet | amber |
"""


def _chunk(
    text: str,
    *,
    token_count: int | None = None,
    sequence: int = 0,
    **metadata: object,
) -> Chunk:
    """Чанк с предсказуемыми метаданными; ``metadata`` переопределяет базу."""
    merged: dict[str, object] = {
        "block_type": "text",
        "parent_id": "h_1",
        "chunk_order": sequence,
        "breadcrumb": ["Раздел"],
    }
    merged.update(metadata)
    return Chunk(
        id=uuid.UUID(int=sequence + 1),
        document_id=_DOCUMENT_ID,
        document_version=1,
        sequence=sequence,
        text=text,
        token_count=len(tokenize(text)) if token_count is None else token_count,
        text_for_embedding=None,
        metadata=merged,  # type: ignore[arg-type]
    )


_AC3_CHUNKS: tuple[Chunk, ...] = (
    _chunk(_AC3_CHUNK_TEXTS[0], token_count=46, sequence=0, chunk_order=0),
    _chunk(_AC3_CHUNK_TEXTS[1], token_count=46, sequence=1, chunk_order=1),
)


# --- AC-3: фикстура с известными потерями ---------------------------------


def test_ac3_fixture_arithmetic_is_exact() -> None:
    """Фикстура действительно даёт 100 уникальных токенов и 10 потерянных."""
    assert len(_KEPT_WORDS) == 90
    markdown_tokens = unique_tokens(_AC3_MARKDOWN)
    chunk_tokens = frozenset().union(
        *(unique_tokens(text) for text in _AC3_CHUNK_TEXTS)
    )
    assert len(markdown_tokens) == 100
    assert len(markdown_tokens - chunk_tokens) == 10
    # Все потерянные слова действительно вне чанков (в т.ч. потерянный заголовок).
    for lost_word in _LOST_WORDS:
        assert normalize(lost_word) not in " ".join(
            normalize(text) for text in _AC3_CHUNK_TEXTS
        )


def test_ac3_metrics_match_manual_calculation() -> None:
    """AC-3: покрытие 0.90, заголовки 0, таблицы 0/1, parent_id 1.0, пустые/дубли 0."""
    source = IntegrityInput(
        markdown=_AC3_MARKDOWN,
        chunks=_AC3_CHUNKS,
        embedding_max_tokens=4096,
    )
    metrics = compute_integrity(source)

    assert metrics.text_coverage == pytest.approx(0.90, abs=1e-6)
    assert metrics.header_coverage == 0.0
    assert metrics.table_chunks == 0
    assert metrics.markdown_tables == 1
    assert metrics.table_ratio == 0.0
    assert metrics.parent_id_coverage == 1.0
    assert metrics.header_parent_share == 1.0
    assert metrics.empty_chunks_share == 0.0
    assert metrics.duplicate_chunks_share == 0.0
    assert metrics.chunks_total == 2


def test_ac3_dropped_header_is_not_covered() -> None:
    """Заголовки фикстуры потеряны: их текст не входит ни в один чанк."""
    metrics = compute_integrity(
        IntegrityInput(
            markdown=_AC3_MARKDOWN,
            chunks=_AC3_CHUNKS,
            embedding_max_tokens=4096,
        )
    )
    assert atx_headers(_AC3_MARKDOWN) == ("Stone bridge", "Silver forest")
    assert metrics.header_coverage == 0.0


# --- text_coverage: множества токенов и overlap ----------------------------


def test_text_coverage_empty_markdown_is_full() -> None:
    metrics = compute_integrity(
        IntegrityInput(markdown="", chunks=(), embedding_max_tokens=8)
    )
    assert metrics.text_coverage == 1.0


def test_text_coverage_without_chunks_is_zero() -> None:
    metrics = compute_integrity(
        IntegrityInput(markdown="apple river", chunks=(), embedding_max_tokens=8)
    )
    assert metrics.text_coverage == 0.0
    assert metrics.chunks_total == 0
    assert metrics.chunk_tokens_p50 == 0.0
    assert metrics.chunk_tokens_p95 == 0.0


def test_overlapping_chunks_do_not_double_count() -> None:
    """Перекрытие не увеличивает покрытие и не «добивает» потерянный токен."""
    markdown = "alpha beta gamma delta epsilon"
    chunks = (
        _chunk("alpha beta gamma", token_count=3, sequence=0),
        _chunk("beta gamma delta", token_count=3, sequence=1),
    )
    metrics = compute_integrity(
        IntegrityInput(markdown=markdown, chunks=chunks, embedding_max_tokens=100)
    )
    # Уникальные токены Markdown: alpha, beta, gamma, delta, epsilon.
    # Покрыты первые четыре (epsilon потерян), дубли beta/gamma не считаются.
    assert metrics.text_coverage == pytest.approx(4 / 5)
    assert metrics.text_coverage < 1.0


def test_text_coverage_is_full_when_chunks_start_with_new_words() -> None:
    """Границы чанков не «теряют» первое слово (G-5, регрессия BPE-бага)."""
    markdown = "alpha beta gamma delta"
    chunks = (
        _chunk("alpha beta", token_count=2, sequence=0),
        _chunk("gamma delta", token_count=2, sequence=1),
    )
    metrics = compute_integrity(
        IntegrityInput(markdown=markdown, chunks=chunks, embedding_max_tokens=100)
    )
    assert metrics.text_coverage == 1.0


def test_text_coverage_ignores_punctuation_and_case() -> None:
    """Слова сравниваются после нормализации: пунктуация и регистр не потери."""
    markdown = "Ёлка, ЗЕЛЁНАЯ; ёж.\n"
    chunks = (_chunk("елка зеленая еж"),)
    metrics = compute_integrity(
        IntegrityInput(markdown=markdown, chunks=chunks, embedding_max_tokens=100)
    )
    assert metrics.text_coverage == 1.0


# --- header_coverage -------------------------------------------------------


def test_header_coverage_when_header_present_in_chunk() -> None:
    markdown = "# Notes\n\nalpha beta gamma\n"
    chunks = (_chunk("# Notes alpha beta gamma"),)
    metrics = compute_integrity(
        IntegrityInput(markdown=markdown, chunks=chunks, embedding_max_tokens=100)
    )
    assert metrics.header_coverage == 1.0


def test_header_coverage_is_normalized_substring() -> None:
    """Регистр, ё и закрывающие решётки не мешают покрытию (ADR-008)."""
    markdown = "## Ёлки и ПАЛКИ ##\n\nтело\n"
    chunks = (_chunk("елки и палки"),)
    metrics = compute_integrity(
        IntegrityInput(markdown=markdown, chunks=chunks, embedding_max_tokens=100)
    )
    assert metrics.header_coverage == 1.0


def test_header_coverage_without_headers_is_full() -> None:
    metrics = compute_integrity(
        IntegrityInput(markdown="просто текст", chunks=(), embedding_max_tokens=8)
    )
    assert metrics.header_coverage == 1.0


def test_header_without_alnum_content_counts_as_uncovered() -> None:
    """Знаменатель — все заголовки (REQ-3 п.2): «# ---» не покрыт → 0."""
    metrics = compute_integrity(
        IntegrityInput(markdown="# ---\n\nalpha\n", chunks=(), embedding_max_tokens=8)
    )
    assert metrics.header_coverage == 0.0


def test_atx_headers_ignores_deeper_levels_and_inline_hashes() -> None:
    markdown = "# One\n###### Six\n####### Seven\ntext # not a header\n"
    assert atx_headers(markdown) == ("One", "Six")
    with pytest.raises(TypeError):
        atx_headers(1)  # type: ignore[arg-type]


# --- parent_id и диагностика G-2 ------------------------------------------


def test_parent_id_coverage_and_header_parent_share() -> None:
    chunks = (
        _chunk("alpha", token_count=1, sequence=0, parent_id="h_1"),
        _chunk("beta", token_count=1, sequence=1, parent_id="doc_abc"),
        _chunk("gamma", token_count=1, sequence=2, parent_id=None),
    )
    metrics = compute_integrity(
        IntegrityInput(markdown="alpha beta gamma", chunks=chunks, embedding_max_tokens=8)
    )
    assert metrics.parent_id_coverage == pytest.approx(2 / 3)
    assert metrics.header_parent_share == pytest.approx(1 / 3)


def test_blank_parent_id_is_not_coverage() -> None:
    chunks = (_chunk("alpha", token_count=1, parent_id="   "),)
    metrics = compute_integrity(
        IntegrityInput(markdown="alpha", chunks=chunks, embedding_max_tokens=8)
    )
    assert metrics.parent_id_coverage == 0.0
    assert metrics.header_parent_share == 0.0


def test_chunk_without_metadata_mapping_is_tolerated() -> None:
    chunk = Chunk(
        id=uuid.UUID(int=7),
        document_id=_DOCUMENT_ID,
        document_version=1,
        sequence=0,
        text="alpha",
        token_count=1,
        metadata=None,  # type: ignore[arg-type]
    )
    metrics = compute_integrity(
        IntegrityInput(markdown="alpha", chunks=(chunk,), embedding_max_tokens=8)
    )
    assert metrics.parent_id_coverage == 0.0
    assert metrics.table_chunks == 0


# --- пустые чанки и дубликаты ---------------------------------------------


def test_empty_and_duplicate_shares() -> None:
    chunks = (
        _chunk("Alpha", token_count=1, sequence=0),
        _chunk("alpha", token_count=1, sequence=1),
        _chunk("   ", token_count=0, sequence=2),
        _chunk("beta", token_count=1, sequence=3),
    )
    metrics = compute_integrity(
        IntegrityInput(markdown="alpha beta", chunks=chunks, embedding_max_tokens=8)
    )
    assert metrics.empty_chunks_share == pytest.approx(0.25)
    assert metrics.duplicate_chunks_share == pytest.approx(0.25)
    assert metrics.chunks_total == 4


def test_no_duplicates_and_no_empty_chunks() -> None:
    chunks = (
        _chunk("alpha", token_count=1, sequence=0),
        _chunk("beta", token_count=1, sequence=1),
    )
    metrics = compute_integrity(
        IntegrityInput(markdown="alpha beta", chunks=chunks, embedding_max_tokens=8)
    )
    assert metrics.empty_chunks_share == 0.0
    assert metrics.duplicate_chunks_share == 0.0


# --- перцентили (nearest-rank) --------------------------------------------


def test_percentiles_nearest_rank() -> None:
    """AC: для [1, 2, 3, 4] → p50 = 2.0, p95 = 4.0 (nearest-rank)."""
    values = [1, 2, 3, 4]
    assert percentile_nearest_rank(values, 50) == 2.0
    assert percentile_nearest_rank(values, 95) == 4.0
    assert values == [1, 2, 3, 4]  # вход не мутируется


def test_percentiles_of_empty_sequence_are_zero() -> None:
    assert percentile_nearest_rank([], 50) == 0.0
    assert percentile_nearest_rank([], 95) == 0.0


def test_percentiles_via_compute_integrity() -> None:
    chunks = tuple(
        _chunk(f"word{index}", token_count=count, sequence=index)
        for index, count in enumerate((1, 2, 3, 4))
    )
    metrics = compute_integrity(
        IntegrityInput(markdown="word0 word1 word2 word3", chunks=chunks, embedding_max_tokens=100)
    )
    assert metrics.chunk_tokens_p50 == 2.0
    assert metrics.chunk_tokens_p95 == 4.0


def test_percentile_validation() -> None:
    with pytest.raises(ValueError):
        percentile_nearest_rank([1], 0)
    with pytest.raises(ValueError):
        percentile_nearest_rank([1], 101)
    with pytest.raises(TypeError):
        percentile_nearest_rank([1], 50.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        percentile_nearest_rank([1], True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        percentile_nearest_rank("123", 50)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        percentile_nearest_rank([1, "2"], 50)  # type: ignore[list-item]
    with pytest.raises(ValueError):
        percentile_nearest_rank([1, -2], 50)


# --- переполнение лимита эмбеддера ----------------------------------------


def test_overflow_share() -> None:
    chunks = (
        _chunk("alpha", token_count=10, sequence=0),
        _chunk("beta", token_count=100, sequence=1),
        _chunk("gamma", token_count=101, sequence=2),
    )
    metrics = compute_integrity(
        IntegrityInput(
            markdown="alpha beta gamma", chunks=chunks, embedding_max_tokens=100
        )
    )
    assert metrics.overflow_share == pytest.approx(1 / 3)


def test_no_overflow() -> None:
    chunks = (_chunk("alpha", token_count=100, sequence=0),)
    metrics = compute_integrity(
        IntegrityInput(markdown="alpha", chunks=chunks, embedding_max_tokens=100)
    )
    assert metrics.overflow_share == 0.0


def test_token_count_validation() -> None:
    negative = (_chunk("alpha", token_count=-1),)
    with pytest.raises(ValueError):
        compute_integrity(
            IntegrityInput(markdown="alpha", chunks=negative, embedding_max_tokens=8)
        )
    fractional = (_chunk("alpha", token_count=1.5),)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        compute_integrity(
            IntegrityInput(markdown="alpha", chunks=fractional, embedding_max_tokens=8)
        )


# --- таблицы ---------------------------------------------------------------


_TWO_TABLES_MARKDOWN = """# A

| a | b |
|---|---|
| 1 | 2 |

text

| c | d |
|:--|--:|
| 3 | 4 |
"""


def test_count_markdown_tables() -> None:
    assert count_markdown_tables(_TWO_TABLES_MARKDOWN) == 2
    assert count_markdown_tables("# A\n\nno tables here\n") == 0
    with pytest.raises(TypeError):
        count_markdown_tables(None)  # type: ignore[arg-type]


def test_table_separator_requires_two_pipes_and_dash() -> None:
    """Одиночный ``|---`` и вырожденные ``| |`` не считаются таблицей."""
    assert count_markdown_tables("a | b\n|---\n| 1 | 2 |\n") == 0
    assert count_markdown_tables("a | b\n | \n| 1 | 2 |\n") == 0
    # Строка-заголовок без буквенно-цифрового содержимого — тоже не таблица.
    assert count_markdown_tables("| |\n|---|---|\n| 1 | 2 |\n") == 0


def test_repeated_separator_counts_once() -> None:
    markdown = "| a | b |\n|---|---|\n|---|---|\n| 1 | 2 |\n"
    assert count_markdown_tables(markdown) == 1


def test_table_ratio_and_counts() -> None:
    chunks = (
        _chunk("alpha", token_count=5, sequence=0),
        _chunk("| a | b |", token_count=5, sequence=1, block_type="table"),
        _chunk("| c | d |", token_count=5, sequence=2, block_type="table"),
    )
    metrics = compute_integrity(
        IntegrityInput(
            markdown=_TWO_TABLES_MARKDOWN, chunks=chunks, embedding_max_tokens=100
        )
    )
    assert metrics.table_chunks == 2
    assert metrics.markdown_tables == 2
    assert metrics.table_ratio == 1.0


def test_table_ratio_is_zero_without_markdown_tables() -> None:
    chunks = (_chunk("| a | b |", token_count=5, block_type="table"),)
    metrics = compute_integrity(
        IntegrityInput(markdown="plain text", chunks=chunks, embedding_max_tokens=100)
    )
    assert metrics.table_chunks == 1
    assert metrics.markdown_tables == 0
    assert metrics.table_ratio == 0.0


def test_table_ratio_is_not_clamped() -> None:
    """Одна таблица может дать несколько табличных чанков (ratio > 1)."""
    chunks = (
        _chunk("| a | b |", token_count=5, sequence=0, block_type="table"),
        _chunk("| c | d |", token_count=5, sequence=1, block_type="table"),
    )
    metrics = compute_integrity(
        IntegrityInput(
            markdown="| a | b |\n|---|---|\n| 1 | 2 |\n",
            chunks=chunks,
            embedding_max_tokens=100,
        )
    )
    assert metrics.markdown_tables == 1
    assert metrics.table_ratio == 2.0


# --- неизменяемость входа --------------------------------------------------


def test_compute_integrity_does_not_mutate_input() -> None:
    markdown = "# Head\n\nalpha beta gamma\n"
    chunks = [_chunk("alpha beta", token_count=2, sequence=0), _chunk("gamma", token_count=1, sequence=1)]
    source = IntegrityInput(
        markdown=markdown, chunks=chunks, embedding_max_tokens=10
    )
    before_source = copy.deepcopy(source)
    before_chunks = copy.deepcopy(tuple(chunks))

    compute_integrity(source)

    assert source == before_source
    assert source.chunks == before_chunks
    assert [chunk.metadata for chunk in source.chunks] == [
        chunk.metadata for chunk in before_chunks
    ]
    assert chunks == list(before_chunks)


def test_integrity_input_snapshots_chunk_sequence() -> None:
    chunks = [_chunk("alpha", token_count=1)]
    source = IntegrityInput(
        markdown="alpha", chunks=chunks, embedding_max_tokens=10
    )
    chunks.append(_chunk("beta", token_count=1, sequence=1))
    assert len(source.chunks) == 1
    assert source.chunks[0].text == "alpha"


def test_integrity_input_is_a_deep_snapshot() -> None:
    """Мутация исходного Chunk/metadata после снимка не меняет метрики."""
    chunk = _chunk("alpha", token_count=1, parent_id="h_1")
    source = IntegrityInput(
        markdown="alpha", chunks=(chunk,), embedding_max_tokens=10
    )
    before = compute_integrity(source)

    chunk.text = "совершенно другой текст"
    chunk.metadata["parent_id"] = "h_9"
    chunk.metadata["block_type"] = "table"
    chunk.token_count = 10_000

    after = compute_integrity(source)
    assert after == before
    assert after.parent_id_coverage == 1.0
    assert after.header_parent_share == 1.0
    assert after.table_chunks == 0


def test_integrity_input_validation() -> None:
    with pytest.raises(TypeError):
        IntegrityInput(markdown=None, chunks=(), embedding_max_tokens=8)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        IntegrityInput(markdown="", chunks=42, embedding_max_tokens=8)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        IntegrityInput(markdown="", chunks=("not a chunk",), embedding_max_tokens=8)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        IntegrityInput(markdown="", chunks=(), embedding_max_tokens="8")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        IntegrityInput(markdown="", chunks=(), embedding_max_tokens=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        IntegrityInput(markdown="", chunks=(), embedding_max_tokens=0)
    with pytest.raises(TypeError):
        compute_integrity("not an input")  # type: ignore[arg-type]


# --- aggregate_integrity (integrity.csv, E2) -------------------------------


def test_aggregate_integrity_macro_mean_and_sums() -> None:
    first = compute_integrity(
        IntegrityInput(
            markdown="# A\n\nalpha beta\n",
            chunks=(
                _chunk("alpha", token_count=3, sequence=0, parent_id="h_1"),
                _chunk("beta", token_count=7, sequence=1, parent_id="doc_z"),
            ),
            embedding_max_tokens=5,
        )
    )
    second = compute_integrity(
        IntegrityInput(
            markdown=_TWO_TABLES_MARKDOWN,
            chunks=(
                _chunk("| a | b |", token_count=5, block_type="table"),
                _chunk("| c | d |", token_count=5, sequence=1, block_type="table"),
            ),
            embedding_max_tokens=100,
        )
    )

    aggregate = aggregate_integrity((first, second), failed_documents=1)

    assert aggregate["documents"] == 2
    assert aggregate["failed_documents"] == 1
    assert aggregate["chunks_total"] == 4
    assert aggregate["text_coverage"] == pytest.approx(
        (first.text_coverage + second.text_coverage) / 2
    )
    assert aggregate["header_parent_share"] == pytest.approx(
        (first.header_parent_share + second.header_parent_share) / 2
    )
    assert aggregate["chunk_tokens_p95"] == pytest.approx(
        (first.chunk_tokens_p95 + second.chunk_tokens_p95) / 2
    )
    assert aggregate["table_chunks"] == 2
    assert aggregate["markdown_tables"] == 2
    assert aggregate["table_ratio"] == 1.0


def test_aggregate_integrity_of_empty_rows() -> None:
    aggregate = aggregate_integrity(())
    assert aggregate["documents"] == 0
    assert aggregate["chunks_total"] == 0
    assert aggregate["text_coverage"] == 0.0
    assert aggregate["chunk_tokens_p50"] == 0.0
    assert aggregate["table_ratio"] == 0.0


def test_aggregate_integrity_does_not_mutate_rows() -> None:
    rows = [
        compute_integrity(
            IntegrityInput(markdown="alpha", chunks=(), embedding_max_tokens=8)
        )
    ]
    before = list(rows)
    aggregate_integrity(rows)
    assert rows == before


def test_aggregate_integrity_validation() -> None:
    with pytest.raises(TypeError):
        aggregate_integrity((), failed_documents=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        aggregate_integrity((), failed_documents=-1)
    with pytest.raises(TypeError):
        aggregate_integrity(({"text_coverage": 1.0},))  # type: ignore[arg-type]


def test_aggregate_keys_cover_all_metrics() -> None:
    aggregate = aggregate_integrity(())
    expected = {
        "documents",
        "chunks_total",
        "failed_documents",
        "text_coverage",
        "header_coverage",
        "parent_id_coverage",
        "header_parent_share",
        "empty_chunks_share",
        "duplicate_chunks_share",
        "chunk_tokens_p50",
        "chunk_tokens_p95",
        "overflow_share",
        "table_chunks",
        "markdown_tables",
        "table_ratio",
    }
    assert set(aggregate) == expected


# --- публичный API пакета --------------------------------------------------


def test_metrics_package_reexports_public_api() -> None:
    import eval.metrics as metrics_package

    assert metrics_package.compute_integrity is compute_integrity
    assert metrics_package.IntegrityMetrics is IntegrityMetrics
    # Пакет реэкспортирует и метрики E1-T3 (retrieval/parent), поэтому
    # проверяем вхождение публичного API integrity, а не точное равенство.
    assert set(metrics_package.__all__) >= {
        "IntegrityInput",
        "IntegrityMetrics",
        "aggregate_integrity",
        "atx_headers",
        "compute_integrity",
        "count_markdown_tables",
        "percentile_nearest_rank",
    }
