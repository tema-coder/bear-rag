"""Загрузка эталонов и Markdown-документов в чанки (REQ-4, REQ-5, REQ-15).

Здесь живёт минимальный слой данных для offline smoke: валидация строк
``labels.jsonl`` и превращение готового Markdown в архитектурные ``Chunk``
через **продовый** ``HybridRagChunker.chunk_architectural``. Парсеры
(``dedoc``/``docling``) не вызываются: вход — уже извлечённый Markdown
(parse-free, ADR-007).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any
from uuid import UUID

from eval.errors import EvalDataError
from eval.metrics.models import GoldQuestion
from rag_parser.core.entities import Chunk, ParsedDocument

__all__ = ["REQUIRED_GOLD_FIELDS", "chunk_markdown", "load_gold"]

#: Обязательные поля строки эталона (REQ-4).
REQUIRED_GOLD_FIELDS: tuple[str, ...] = (
    "question_id",
    "document_id",
    "parent_ids",
    "answer_span",
)


def _require_field(row: Mapping[str, Any], name: str, index: int) -> Any:
    """Достаёт обязательное поле или бросает :class:`EvalDataError`."""
    try:
        return row[name]
    except KeyError as exc:
        raise EvalDataError(
            f"gold row {index} is missing required field {name!r}"
        ) from exc


def load_gold(rows: Iterable[Mapping[str, Any]]) -> tuple[GoldQuestion, ...]:
    """Валидирует строки эталонов и возвращает вопросы (REQ-5).

    Проверяются обязательные поля, уникальность ``question_id``, непустые
    ``answer_span`` и ``parent_ids``. Дополнительные поля (например
    ``question`` для поиска) сохраняются вызывающим: :class:`GoldQuestion`
    несёт только то, что нужно метрикам.

    Args:
        rows: строки JSONL (mapping-и); вход не мутируется.

    Returns:
        Кортеж :class:`GoldQuestion` в порядке входа.

    Raises:
        TypeError: ``rows`` — строка/байты или элемент не mapping.
        EvalDataError: пропущено поле, пустой ``answer_span``/``parent_ids``,
            повтор ``question_id`` или некорректное значение.
    """
    if isinstance(rows, (str, bytes)):
        raise TypeError("gold rows must be an iterable of mappings")
    try:
        items = tuple(rows)
    except TypeError as exc:
        raise TypeError("gold rows must be an iterable of mappings") from exc

    questions: list[GoldQuestion] = []
    seen: set[str] = set()
    for index, row in enumerate(items):
        if not isinstance(row, Mapping):
            raise TypeError(
                f"gold row {index} must be a mapping; got {type(row).__name__}"
            )
        values = {
            name: _require_field(row, name, index)
            for name in REQUIRED_GOLD_FIELDS
        }
        question_id = values["question_id"]
        if not isinstance(question_id, str) or not question_id.strip():
            raise EvalDataError(
                f"gold row {index}: question_id must be a non-empty string"
            )
        if question_id in seen:
            raise EvalDataError(f"duplicate question_id {question_id!r}")
        seen.add(question_id)

        answer_span = values["answer_span"]
        if not isinstance(answer_span, str) or not answer_span.strip():
            raise EvalDataError(
                f"question {question_id!r}: answer_span must be non-empty"
            )
        parent_ids = values["parent_ids"]
        if isinstance(parent_ids, (str, bytes)) or not isinstance(
            parent_ids, Sequence
        ):
            raise EvalDataError(
                f"question {question_id!r}: parent_ids must be a sequence"
            )
        if not parent_ids:
            raise EvalDataError(
                f"question {question_id!r}: parent_ids must not be empty"
            )
        for parent_id in parent_ids:
            if parent_id is None:
                continue
            if not isinstance(parent_id, str) or not parent_id.strip():
                raise EvalDataError(
                    f"question {question_id!r}: parent_ids must contain "
                    "non-empty strings or null"
                )

        try:
            question = GoldQuestion(
                question_id=question_id,
                document_id=values["document_id"],
                parent_ids=tuple(parent_ids),
                answer_span=answer_span,
            )
        except (TypeError, EvalDataError) as exc:
            raise EvalDataError(
                f"question {question_id!r} is invalid: {exc}"
            ) from exc
        questions.append(question)
    return tuple(questions)


def chunk_markdown(
    markdown: str,
    document_id: UUID | str,
    *,
    chunker: str = "recursive",
    chunk_size: int = 200,
    overlap: int = 50,
    document_version: int = 1,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Chunk, ...]:
    """Markdown → архитектурные ``Chunk`` через продовый гибридный чанкер.

    Документ создаётся как :class:`ParsedDocument` без парсинга, затем
    ``document_id`` приводится к ``UUID`` через :func:`dataclasses.replace`
    (AGENTS.md п.7: вход не мутируется). Чанкинг — единственный продовый путь
    ``HybridRagChunker.chunk_architectural`` (REQ-2, REQ-15).

    Args:
        markdown: готовый Markdown документа.
        document_id: UUID или его строковое представление.
        chunker: стратегия текста (``recursive``/``token``/...).
        chunk_size: размер текстового чанка в токенах.
        overlap: перекрытие.
        document_version: версия документа для чанков.
        metadata: метаданные ``ParsedDocument``; копируются.

    Returns:
        Кортеж чанков в порядке документа.

    Raises:
        TypeError: ``markdown`` не строка или ``document_id`` не UUID-строка.
        ValueError: ``chunk_size``/``overlap`` не проходят валидацию чанкера.
    """
    if not isinstance(markdown, str):
        raise TypeError(f"markdown must be str; got {type(markdown).__name__}")
    try:
        identifier = (
            document_id
            if isinstance(document_id, UUID)
            else UUID(str(document_id))
        )
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"document_id must be a UUID; got {document_id!r}"
        ) from exc
    parsed = ParsedDocument(
        document_id=identifier,
        text=markdown,
        blocks=[],
        attachments=[],
        metadata=dict(metadata or {}),
    )
    # Граница перехода к чанкеру: id фиксируется явным replace, даже если
    # ParsedDocument пришёл бы извне с другим типом.
    prepared = replace(parsed, document_id=identifier)

    # Ленивый импорт: пакет ``eval.datasets`` сам по себе не тянет чанкеры.
    from rag_parser.chunkers.hybrid import HybridRagChunker

    engine = HybridRagChunker(
        text_strategy=chunker,
        chunk_size=chunk_size,
        overlap=overlap,
    )
    return tuple(
        engine.chunk_architectural(prepared, document_version=document_version)
    )
