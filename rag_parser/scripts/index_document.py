"""CLI индексации документа: parse → chunk → index → (search) (REQ-15, AC-8).

Запуск::

    python -m rag_parser.scripts.index_document <path> [опции]

Контракт вывода и поведения:

* **stdout — ровно один JSON-объект** с ключами ``parse``/``index``/``search``
  (``orjson``, ``OPT_INDENT_2``). Логи и сообщения об ошибках идут в stderr,
  поэтому вывод парсится без фильтрации;
* **коды выхода**: ``0`` успех; ``2`` неверные аргументы/файл/формат;
  ``3`` :class:`ModelUnavailableError`; ``4`` :class:`VectorStoreUnavailableError`;
  ``5`` :class:`NoChunksError`. Traceback в stderr не печатается без ``--debug``;
* **детерминированный ``document_id``**: без ``--document-id`` это
  ``uuid5(DOCUMENT_NAMESPACE, str(resolved_path))``, поэтому повторный запуск
  на том же файле идемпотентен (AC-2) — прежние точки вытесняются
  ``delete``-ом в :class:`IndexDocumentService`;
* **иммутабельность**: ``ParsedDocument`` и ``Chunk`` не мутируются —
  нужные поля подменяются через :func:`dataclasses.replace`;
* **инъекция графа сервисов**: параметр ``services`` в :func:`main` позволяет
  тестам подставить ``PipelineServices`` из stub-провайдеров.

Модуль не собирает провайдеров на импорте: ``get_services`` вызывается
лениво внутри :func:`main`, поэтому ``--help`` и ошибки аргументов не
загружают модели и не открывают соединений.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import mimetypes
import sys
import traceback
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional
from uuid import UUID, uuid5

import orjson
import structlog

from rag_parser.api.dependencies import get_parser
from rag_parser.chunkers.hybrid import HybridRagChunker
from rag_parser.core.config import settings
from rag_parser.core.entities import ParsedDocument
from rag_parser.core.errors import (
    ConfigurationError,
    InvalidQueryError,
    ModelUnavailableError,
    NoChunksError,
    VectorStoreUnavailableError,
)
from rag_parser.core.interfaces import DocumentError
from rag_parser.core.ids import canonical_document_id
from rag_parser.core.ports import RetrievalFilters
from rag_parser.parsers.result_mapper import map_parse_result_to_parsed_document

if TYPE_CHECKING:  # pragma: no cover - только для аннотаций, без импорта на старте
    from rag_parser.api.composition import PipelineServices

__all__ = [
    "DOCUMENT_NAMESPACE",
    "EXIT_MODEL_UNAVAILABLE",
    "EXIT_NO_CHUNKS",
    "EXIT_OK",
    "EXIT_UNEXPECTED",
    "EXIT_USAGE",
    "EXIT_VECTOR_STORE_UNAVAILABLE",
    "SUPPORTED_CHUNKING",
    "main",
]

# --------------------------------------------------------------------------- #
# Контракт (коды выхода, неймспейс id, границы)
# --------------------------------------------------------------------------- #

#: Успешная индексация (и/или поиск).
EXIT_OK = 0
#: Непредвиденная ошибка: код вне контракта CLI, но не 0 — сбой должен быть виден.
EXIT_UNEXPECTED = 1
#: Неверные аргументы, файл не найден, формат/парсинг/конфигурация.
EXIT_USAGE = 2
#: Модель недоступна (нет весов/сети/зависимостей).
EXIT_MODEL_UNAVAILABLE = 3
#: Векторное хранилище недоступно.
EXIT_VECTOR_STORE_UNAVAILABLE = 4
#: У документа нет чанков — индексировать нечего.
EXIT_NO_CHUNKS = 5

#: Неймспейс uuid5 для детерминированного id документа. Часть контракта
#: идемпотентности: менять значение нельзя без переиндексации всех документов.
DOCUMENT_NAMESPACE = UUID("3d5f9a7c-1b2e-4f60-9c8a-7e4d2b1f0a63")

#: Стратегии текстового чанкинга, которые принимает ``HybridRagChunker``.
SUPPORTED_CHUNKING = ("recursive", "token", "sentence", "semantic")

#: Потолок ``--top-k`` (совпадает с ``SEARCH_TOP_K_MAX`` use case-а поиска).
TOP_K_MAX = 100

#: Сколько символов текста хита печатать в JSON: полный текст документа в
#: stdout не нужен, а хит должен оставаться читаемым.
HIT_TEXT_MAX_CHARS = 200


class _UsageError(RuntimeError):
    """Ошибка аргументов/пути: мапится в :data:`EXIT_USAGE` (код 2)."""


# --------------------------------------------------------------------------- #
# Аргументы
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    """Собирает парсер аргументов CLI (без побочных эффектов)."""
    parser = argparse.ArgumentParser(
        prog="python -m rag_parser.scripts.index_document",
        description="Parse → chunk → index a document; optionally run a search.",
    )
    parser.add_argument("path", help="path to the document to index")
    parser.add_argument(
        "--document-id",
        default=None,
        help="explicit document UUID (default: uuid5 of the resolved path)",
    )
    parser.add_argument(
        "--session-id",
        default=settings.DEFAULT_SESSION_ID,
        help="index session (default: settings.DEFAULT_SESSION_ID)",
    )
    parser.add_argument(
        "--document-version",
        type=int,
        default=1,
        help="document version stored in the payload (default: 1)",
    )
    parser.add_argument(
        "--chunking",
        choices=SUPPORTED_CHUNKING,
        default="recursive",
        help="text chunking strategy (default: recursive)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="chunk size (default: settings.DEFAULT_CHUNK_SIZE)",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=None,
        help="chunk overlap (default: settings.DEFAULT_OVERLAP)",
    )
    parser.add_argument(
        "--search",
        dest="search_query",
        default=None,
        metavar="QUERY",
        help="run a hybrid search after indexing",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="search top-k, clamped to [1, 100] (default: settings.SEARCH_TOP_K)",
    )
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="disable reranking for the search step",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="print tracebacks to stderr on failure",
    )
    return parser


# --------------------------------------------------------------------------- #
# Вход и id документа
# --------------------------------------------------------------------------- #
def _resolve_path(raw: str) -> Path:
    """Приводит аргумент к абсолютному пути и проверяет существование.

    Raises:
        _UsageError: путь не существует или это не обычный файл (код 2).
            Проверка стоит до сборки сервисов — на опечатке в пути граф не
            строится.
    """
    path = Path(raw).expanduser().resolve()
    if not path.exists():
        raise _UsageError(f"file not found: {path}")
    if not path.is_file():
        raise _UsageError(f"not a regular file: {path}")
    return path


def _document_uuid(raw: Optional[str], path: Path) -> UUID:
    """Id документа: явный ``--document-id`` или ``uuid5`` от абсолютного пути.

    Детерминированность (AC-2) держится на ``resolved_path``: относительный и
    абсолютный аргументы одного файла дают одинаковый id.

    Raises:
        _UsageError: ``--document-id`` не является UUID (код 2).
    """
    if raw is None:
        return uuid5(DOCUMENT_NAMESPACE, str(path))
    try:
        return UUID(raw)
    except (AttributeError, TypeError, ValueError) as exc:
        raise _UsageError(f"--document-id is not a valid UUID: {raw!r}") from exc


# --------------------------------------------------------------------------- #
# Пайплайн
# --------------------------------------------------------------------------- #
def _mime_type(path: Path) -> Optional[str]:
    """MIME-тип по расширению (payload A.3); ``None`` — неизвестен."""
    return mimetypes.guess_type(path.name)[0]


def _chunk(
    parsed_document: ParsedDocument,
    document_uuid: UUID,
    args: argparse.Namespace,
    services: "PipelineServices",
) -> tuple:
    """Чанкует документ и приводит ``document_id`` чанков к выбранному id.

    ``Chunk`` — frozen dataclass, поэтому id подменяется через
    :func:`dataclasses.replace` (AGENTS.md п.7): входные чанки не мутируются.

    Raises:
        _UsageError: несовместимые ``--chunk-size``/``--overlap`` (код 2).
    """
    config = services.settings
    chunk_size = (
        args.chunk_size if args.chunk_size is not None else config.DEFAULT_CHUNK_SIZE
    )
    overlap = args.overlap if args.overlap is not None else config.DEFAULT_OVERLAP
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise _UsageError(
            "--chunk-size must be > 0 and 0 <= --overlap < --chunk-size"
        )
    chunker = HybridRagChunker(
        text_strategy=args.chunking,
        chunk_size=chunk_size,
        overlap=overlap,
    )
    return tuple(
        replace(chunk, document_id=document_uuid)
        for chunk in chunker.chunk_architectural(
            parsed_document, args.document_version
        )
    )


def _top_k(raw: Optional[int], default: int) -> int:
    """``--top-k`` с дефолтом и clamp в ``[1, TOP_K_MAX]``."""
    value = default if raw is None else raw
    return max(1, min(TOP_K_MAX, int(value)))


def _search(
    services: "PipelineServices", args: argparse.Namespace
) -> Dict[str, Any]:
    """Выполняет гибридный поиск в скоупе сессии (tenant/space — из настроек)."""
    config = services.settings
    filters = RetrievalFilters.scoped(
        args.session_id,
        config.DEFAULT_TENANT_ID,
        config.DEFAULT_SPACE_ID,
    )
    result = services.searcher.execute(
        args.search_query,
        filters,
        top_k=_top_k(args.top_k, config.SEARCH_TOP_K),
        use_rerank=not args.no_rerank,
    )
    return {
        "query": result.query,
        "hits": [
            {
                "chunk_id": hit.chunk_id,
                "score": hit.score,
                "text": _hit_text(hit),
            }
            for hit in result.hits
        ],
        "total_ms": result.timings.total_ms,
    }


def _hit_text(hit: Any) -> str:
    """Текст хита из payload, усечённый до :data:`HIT_TEXT_MAX_CHARS`.

    Отсутствующий/нестроковый ``text`` даёт пустую строку — контракт поля
    ``str`` не нарушается.
    """
    text = hit.payload.get("text")
    return (text if isinstance(text, str) else "")[:HIT_TEXT_MAX_CHARS]


def _run(
    args: argparse.Namespace,
    services: Optional["PipelineServices"],
) -> Dict[str, Any]:
    """Полный поток ``parse → chunk → index → (search)`` и JSON-payload.

    ``get_services`` вызывается лениво и только если граф не инжектирован:
    ошибки аргументов/пути до этого шага не собирают провайдеров.
    """
    path = _resolve_path(args.path)
    document_uuid = _document_uuid(args.document_id, path)
    # L-01: payload, фильтры и вывод CLI — одна каноническая dashed-форма.
    document_id = canonical_document_id(document_uuid)
    if args.document_version < 1:
        raise _UsageError("--document-version must be >= 1")
    if services is None:
        from rag_parser.api.composition import get_services

        services = get_services()

    parse_result = get_parser(str(path)).parse(path)
    parsed_document = replace(
        map_parse_result_to_parsed_document(parse_result),
        document_id=document_uuid,
    )
    chunks = _chunk(parsed_document, document_uuid, args, services)

    index_result = services.indexer.execute(
        document_id=document_id,
        chunks=chunks,
        session_id=args.session_id,
        filename=path.name,
        mime_type=_mime_type(path),
        document_version=args.document_version,
    )
    search_payload = (
        _search(services, args) if args.search_query is not None else None
    )
    return {
        "parse": {
            "document_id": document_id,
            "filename": path.name,
            "format": parse_result.format,
            "chunks": len(chunks),
        },
        "index": dataclasses.asdict(index_result),
        "search": search_payload,
    }


# --------------------------------------------------------------------------- #
# Ошибки и вывод
# --------------------------------------------------------------------------- #
def _exit_code(exc: BaseException) -> int:
    """Код выхода по типу исключения (контракт CLI, REQ-15)."""
    if isinstance(exc, ModelUnavailableError):
        return EXIT_MODEL_UNAVAILABLE
    if isinstance(exc, VectorStoreUnavailableError):
        return EXIT_VECTOR_STORE_UNAVAILABLE
    if isinstance(exc, NoChunksError):
        return EXIT_NO_CHUNKS
    if isinstance(
        exc, (_UsageError, ConfigurationError, DocumentError, InvalidQueryError)
    ):
        return EXIT_USAGE
    return EXIT_UNEXPECTED


def _describe(exc: BaseException) -> str:
    """Однострочное безопасное описание ошибки (без текста документа/URL/ключей).

    Для ошибок модели и хранилища сообщение исключения не используется:
    провайдер/адаптер может вложить в него адрес Qdrant или ключ. Для
    остальных доменных ошибок текст свой (аргументы/путь), а непредвиденные
    исключения сводятся к имени типа.
    """
    if isinstance(exc, ModelUnavailableError):
        return (
            "model unavailable "
            f"(role={exc.role or 'unknown'}, model={exc.model_name or 'unknown'})"
        )
    if isinstance(exc, VectorStoreUnavailableError):
        return "vector store unavailable"
    if isinstance(exc, NoChunksError):
        return "document has no chunks to index"
    if isinstance(
        exc, (_UsageError, ConfigurationError, DocumentError, InvalidQueryError)
    ):
        return str(exc)
    return type(exc).__name__


def _report(exc: BaseException, *, debug: bool) -> None:
    """Печатает ошибку в stderr; traceback — только при ``--debug``."""
    if debug:
        traceback.print_exc(file=sys.stderr)
    sys.stderr.write(f"error: {_describe(exc)}\n")


def _emit(payload: Dict[str, Any]) -> None:
    """Пишет единственный JSON-объект в stdout (REQ-15)."""
    sys.stdout.write(
        orjson.dumps(payload, option=orjson.OPT_INDENT_2).decode("utf-8") + "\n"
    )


def _stderr_logging(debug: bool) -> logging.Handler:
    """Направляет логи ``rag_parser`` в stderr, чтобы stdout оставался JSON.

    Уровень ``WARNING`` по умолчанию (``info`` сервисов не шумит), ``DEBUG``
    при ``--debug``. Хендлер добавляется на время вызова и снимается в
    ``finally`` — глобальная конфигурация логирования не остаётся изменённой.
    """
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel(logging.DEBUG if debug else logging.WARNING)
    return handler


def _structlog_stderr() -> dict:
    """Переводит structlog-события (``model_loaded`` и др.) в stderr (D-01).

    ``api.observability.log_event`` пишет через ``structlog.get_logger``. В
    CLI модуль ``rag_parser.main`` не импортируется, поэтому structlog
    остаётся с дефолтным ``PrintLoggerFactory`` (stdout) и ломает контракт
    «stdout — ровно один JSON». Возвращает прежнюю конфигурацию, чтобы
    ``main`` восстановил её в ``finally`` (без глобального эффекта).
    """
    previous = structlog.get_config()
    structlog.configure(
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
    )
    return previous


def _restore_structlog(previous: dict) -> None:
    """Возвращает конфигурацию structlog, снятую :func:`_structlog_stderr`."""
    structlog.configure(**previous)


# --------------------------------------------------------------------------- #
# Точка входа
# --------------------------------------------------------------------------- #
def main(
    argv: "list[str] | None" = None,
    services: "PipelineServices | None" = None,
) -> int:
    """Запускает CLI и возвращает код выхода (0/2/3/4/5; 1 — непредвиденное).

    Args:
        argv: аргументы командной строки; ``None`` — ``sys.argv[1:]``.
        services: готовый граф сервисов (тесты); ``None`` — ``get_services()``.

    Returns:
        Код выхода согласно контракту REQ-15.
    """
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as exc:  # argparse: --help → 0, ошибка аргументов → 2
        return int(exc.code or EXIT_OK)

    previous_level = logging.getLogger().level
    handler = _stderr_logging(args.debug)
    previous_structlog = _structlog_stderr()
    try:
        payload = _run(args, services)
    except Exception as exc:  # noqa: BLE001 - граница CLI: любой сбой → код
        _report(exc, debug=args.debug)
        return _exit_code(exc)
    finally:
        _restore_structlog(previous_structlog)
        logging.getLogger().removeHandler(handler)
        logging.getLogger().setLevel(previous_level)

    _emit(payload)
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover - запуск как модуля
    raise SystemExit(main())
