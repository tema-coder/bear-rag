"""Матрица приёмки всех форматов стенда BEAR (REQ-D4, AC-4).

Скрипт перебирает все расширения из ``rag_parser`` (17 расширений / 14
форматов), для каждого файла проходит путь parse → chunk → index → 3 запроса
и пишет машинно-читаемый JSON + Markdown-отчёт
``stand/reports/acceptance-<date>.md``.

Статусы:

* ``ok`` — parse, chunk, index и search прошли без исключений;
* ``degraded`` — формат обработан частично; причина и владелец обязательны
  (нет Docling/OCR, LibreOffice, пустой результат, отключён индекс);
* ``skipped`` — формат не запускался; причина и владелец обязательны
  (нет фикстуры, флаг ``--skip-images``).

Ни один формат не должен привести к необработанному исключению: ошибки
парсера/индекса/поиска ловятся и попадают в отчёт строкой без traceback.
Модуль не читает секреты, не ходит в сеть и по умолчанию использует
``InMemoryVectorIndex``.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import importlib.util
import json
import re
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from bear.domain.dto import RetrievalScope
from bear.infrastructure.auth.authorization import AllowAllAuthorization
from bear.infrastructure.models.manifest import ModelManifest, load_manifest
from bear.infrastructure.models.resolver import ModelResolver
from bear.infrastructure.persistence.memory.repositories import InMemoryChunkRepository
from bear.infrastructure.vector.memory import InMemoryVectorIndex
from stand.indexing import build_index
from stand.models import collection_spec, default_config, resolve_config
from stand.pipeline import chunk_document, parse_file
from stand.services import scope_for, synthetic_user
from stand.state import StandConfig

__all__ = [
    "DEFAULT_QUERIES",
    "IMAGE_EXTENSIONS",
    "AcceptanceReport",
    "FormatResult",
    "build_parser",
    "ensure_fixture",
    "main",
    "run_acceptance",
    "supported_extensions",
]

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_DIR = REPO_ROOT / "input"
DEFAULT_FIXTURES_DIR = REPO_ROOT / "temp" / "stand-fixtures" / "acceptance"
DEFAULT_REPORTS_DIR = REPO_ROOT / "stand" / "reports"

STATUS_OK = "ok"
STATUS_DEGRADED = "degraded"
STATUS_SKIPPED = "skipped"

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")
DOCLING_EXTENSIONS = (".pdf", *IMAGE_EXTENSIONS)
LIBREOFFICE_EXTENSIONS = (".doc", ".odt", ".rtf", ".xls")
GENERATED_TEXT_EXTENSIONS = (".csv", ".tsv", ".htm")

DEFAULT_QUERIES: tuple[str, ...] = ("документ", "таблица", "поиск")
QUERIES_PER_FORMAT = 3
DEFAULT_TOP_K = 5
DEFAULT_PREFETCH = 20
LIBREOFFICE_TIMEOUT_SECONDS = 120

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_FAILED = 1

_WORD_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁё_]{3,}")
#: Абсолютные пути в сообщениях зависимостей делают отчёт невоспроизводимым
#: (tmp-каталоги). Заменяем на ``<path>``, сохраняя смысл ошибки.
_PATH_RE = re.compile(r"(?<![\w])(?:/[A-Za-z0-9_.\-]+){2,}")

_OWNER_DEDOC = "dedoc"
_OWNER_DOCLING = "docling"
_OWNER_LIBREOFFICE = "libreoffice"
_OWNER_FIXTURE = "fixture"
_OWNER_OPERATOR = "operator"


class UsageError(Exception):
    """Невалидные аргументы командной строки (код возврата 2)."""


# ----------------------------------------------------------------------
# Расширения и владельцы
# ----------------------------------------------------------------------


def supported_extensions() -> tuple[str, ...]:
    """Все расширения парсера в стабильном порядке (17 из ``rag_parser``).

    Импорт ленивый: модуль можно использовать в тестах и на стенде без
    загрузки dedoc/dockling до первого разбора.
    """

    from rag_parser.parsers.dedoc_parser import (
        SUPPORTED_EXTENSIONS as parser_extensions,
    )

    return tuple(dict.fromkeys(str(ext).lower() for ext in parser_extensions))


def _owner_for(extension: str) -> str:
    if extension in DOCLING_EXTENSIONS:
        return _OWNER_DOCLING
    if extension in LIBREOFFICE_EXTENSIONS:
        return _OWNER_LIBREOFFICE
    return _OWNER_DEDOC


def _human_error(exc: BaseException, *, limit: int = 300) -> str:
    message = " ".join(str(exc).split()) or type(exc).__name__
    message = _PATH_RE.sub("<path>", message)
    return message[:limit]


def _error_reason(exc: BaseException, extension: str) -> str:
    name = type(exc).__name__
    message = _human_error(exc)
    lowered = message.lower()
    if extension in DOCLING_EXTENSIONS and "docling" in lowered:
        return f"Docling недоступен/упал: {message}"
    if extension in LIBREOFFICE_EXTENSIONS and (
        "libreoffice" in lowered or "soffice" in lowered
    ):
        return f"LibreOffice недоступен/упал: {message}"
    return f"{name}: {message}"


# ----------------------------------------------------------------------
# Фикстуры
# ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Fixture:
    """Источник файла для формата: путь + причина отсутствия."""

    extension: str
    path: Path | None
    reason: str | None = None

    @property
    def available(self) -> bool:
        return self.path is not None


def _files_by_extension(directory: Path) -> dict[str, list[Path]]:
    grouped: dict[str, list[Path]] = {}
    if not directory.is_dir():
        return grouped
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        grouped.setdefault(path.suffix.lower(), []).append(path)
    return grouped


def _libreoffice_binary() -> str | None:
    for name in ("soffice", "libreoffice"):
        found = shutil.which(name)
        if found:
            return found
    for candidate in ("/usr/bin/libreoffice", "/usr/bin/soffice"):
        if Path(candidate).is_file():
            return candidate
    return None


def _docling_available() -> bool:
    return importlib.util.find_spec("docling") is not None


def _pil_available() -> bool:
    return importlib.util.find_spec("PIL") is not None


def _write_text_fixture(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".csv":
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerows(
                [
                    ("id", "query", "answer"),
                    ("1", "поиск документов", "таблица результатов"),
                    ("2", "таблица данных", "текстовый документ"),
                ]
            )
    elif path.suffix == ".tsv":
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerows(
                [
                    ("id", "query", "answer"),
                    ("1", "поиск документов", "таблица результатов"),
                    ("2", "таблица данных", "текстовый документ"),
                ]
            )
    else:
        path.write_text(
            "<!DOCTYPE html>\n"
            "<html lang=\"ru\"><head><meta charset=\"utf-8\">"
            "<title>Acceptance fixture</title></head><body>"
            "<h1>Матрица форматов</h1>"
            "<p>Тестовый документ для проверки поиска и таблиц.</p>"
            "<table><tr><td>1</td><td>поиск документов</td></tr>"
            "<tr><td>2</td><td>таблица данных</td></tr></table>"
            "</body></html>\n",
            encoding="utf-8",
        )


def _generate_image_fixture(path: Path) -> None:
    from PIL import Image, ImageDraw

    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (720, 240), "white")
    draw = ImageDraw.Draw(image)
    draw.text((30, 40), "Acceptance fixture", fill="black")
    draw.text((30, 90), "Матрица форматов: документ, таблица, поиск", fill="black")
    if path.suffix in (".jpg", ".jpeg"):
        image.save(path, format="JPEG", quality=90)
    else:
        image.save(path, format="PNG")


def _convert_xls(source: Path, target: Path) -> str | None:
    """Конвертирует ``.xlsx`` → ``.xls`` через LibreOffice.

    Возвращает причину ошибки или ``None`` при успехе.
    """

    binary = _libreoffice_binary()
    if binary is None:
        return "LibreOffice не найден (нужен для конвертации .xlsx → .xls)"

    target.parent.mkdir(parents=True, exist_ok=True)
    profile = target.parent / ".lo-profile"
    profile.mkdir(parents=True, exist_ok=True)
    command = [
        binary,
        f"-env:UserInstallation={profile.resolve().as_uri()}",
        "--headless",
        "--norestore",
        "--convert-to",
        "xls",
        "--outdir",
        str(target.parent),
        str(source),
    ]
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=LIBREOFFICE_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return f"LibreOffice не смог конвертировать {source.name}: {_human_error(exc)}"

    produced = target.parent / f"{source.stem}.xls"
    if produced.is_file() and produced != target:
        produced.replace(target)
    if not target.is_file():
        detail = _human_error(RuntimeError(completed.stderr or completed.stdout))
        return f"LibreOffice не создал .xls ({detail or 'exit ' + str(completed.returncode)})"
    return None


def ensure_fixture(
    extension: str,
    *,
    input_dir: str | Path = DEFAULT_INPUT_DIR,
    fixtures_dir: str | Path = DEFAULT_FIXTURES_DIR,
) -> Fixture:
    """Находит или создаёт минимальную фикстуру для расширения.

    Приоритет: ``input/`` → ранее сгенерированная фикстура → генерация.
    Возвращает ``Fixture`` с причиной, если файл получить нельзя.
    """

    ext = str(extension).lower()
    if not ext.startswith("."):
        ext = f".{ext}"
    inputs = _files_by_extension(Path(input_dir))
    if inputs.get(ext):
        return Fixture(ext, inputs[ext][0])

    generated_dir = Path(fixtures_dir)
    target = generated_dir / f"fixture{ext}"
    if target.is_file() and target.stat().st_size > 0:
        return Fixture(ext, target)

    if ext in GENERATED_TEXT_EXTENSIONS:
        _write_text_fixture(target)
        return Fixture(ext, target)

    if ext in IMAGE_EXTENSIONS:
        if not _pil_available():
            return Fixture(ext, None, "PIL недоступен: нечем создать изображение")
        _generate_image_fixture(target)
        return Fixture(ext, target)

    if ext == ".xls":
        source_candidates = [
            *inputs.get(".xlsx", []),
            *_files_by_extension(generated_dir).get(".xlsx", []),
        ]
        if not source_candidates:
            return Fixture(ext, None, "нет .xlsx источника для конвертации в .xls")
        reason = _convert_xls(source_candidates[0], target)
        if reason is not None:
            return Fixture(ext, None, reason)
        return Fixture(ext, target)

    return Fixture(ext, None, f"нет фикстуры {ext} в {Path(input_dir)}")


# ----------------------------------------------------------------------
# Результаты
# ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FormatResult:
    """Строка матрицы приёмки по одному расширению."""

    extension: str
    status: str
    reason: str | None = None
    owner: str | None = None
    fixture: str | None = None
    chunks: int = 0
    points: int = 0
    parse_ms: float | None = None
    chunk_ms: float | None = None
    index_ms: float | None = None
    search_ms: float | None = None
    search_p95_ms: float | None = None
    block_types: Mapping[str, int] = field(default_factory=dict)
    queries: tuple[Mapping[str, Any], ...] = ()
    errors: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK

    def to_record(self) -> dict[str, Any]:
        return {
            "extension": self.extension,
            "status": self.status,
            "reason": self.reason,
            "owner": self.owner,
            "fixture": self.fixture,
            "chunks": int(self.chunks),
            "points": int(self.points),
            "parse_ms": _round(self.parse_ms),
            "chunk_ms": _round(self.chunk_ms),
            "index_ms": _round(self.index_ms),
            "search_ms": _round(self.search_ms),
            "search_p95_ms": _round(self.search_p95_ms),
            "block_types": dict(self.block_types),
            "queries": [dict(row) for row in self.queries],
            "errors": list(self.errors),
        }


def _round(value: float | None) -> float | None:
    if value is None:
        return None
    return round(float(value), 3)


def _distribution(chunks: Sequence[Any]) -> dict[str, int]:
    result: dict[str, int] = {}
    for chunk in chunks:
        block_type = getattr(chunk.block_type, "value", None) or str(chunk.block_type)
        result[block_type] = result.get(block_type, 0) + 1
    return dict(sorted(result.items()))


def _queries_for(text: str, limit: int = QUERIES_PER_FORMAT) -> tuple[str, ...]:
    """Детерминированные запросы из содержимого документа.

    Первые уникальные слова длиной ≥3 символов, добитые дефолтными. Так
    поиск проверяет реальный текст, а не только проводку.
    """

    selected: list[str] = []
    for token in _WORD_RE.findall(str(text).lower()):
        if token in selected:
            continue
        selected.append(token)
        if len(selected) >= limit:
            break
    for fallback in DEFAULT_QUERIES:
        if len(selected) >= limit:
            break
        if fallback not in selected:
            selected.append(fallback)
    return tuple(selected[:limit])


# ----------------------------------------------------------------------
# Один формат
# ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Providers:
    embedding: Any
    sparse: Any
    error: str | None = None


def _resolve_providers(
    config: StandConfig,
    manifest: ModelManifest,
) -> _Providers:
    try:
        resolver = ModelResolver(manifest)
        embedding = resolver.resolve_dense(config.dense_model_id)
        sparse = resolver.resolve_sparse(config.sparse_model_id)
    except Exception as exc:  # noqa: BLE001 - причина попадает в отчёт
        return _Providers(None, None, _error_reason(exc, ""))
    return _Providers(embedding, sparse)


def _search_scope(resolution: Any, document_id: Any) -> RetrievalScope:
    return scope_for(
        resolution.run_id,
        tenant_id="stand",
        document_id=document_id,
    )


async def _search_queries(
    *,
    search_service: Any,
    user: Any,
    scope: RetrievalScope,
    queries: Sequence[str],
) -> tuple[tuple[Mapping[str, Any], ...], tuple[str, ...]]:
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    for query in queries:
        try:
            response = await search_service.search(
                user,
                query,
                scope,
                top_k=DEFAULT_TOP_K,
                prefetch=DEFAULT_PREFETCH,
                rerank_candidates=DEFAULT_TOP_K,
                use_rerank=False,
                include_diagnostics=False,
            )
        except Exception as exc:  # noqa: BLE001 - поиск не должен ронять матрицу
            errors.append(f"search {query!r}: {_human_error(exc)}")
            rows.append({"query": query, "results": 0, "total_ms": None})
            continue
        timings = dict(getattr(response, "timings", {}) or {})
        rows.append(
            {
                "query": query,
                "results": len(getattr(response, "results", ()) or ()),
                "total_ms": _round(timings.get("total_ms")),
            }
        )
    return tuple(rows), tuple(errors)


def _run_format(
    extension: str,
    *,
    fixture: Fixture,
    config: StandConfig,
    resolution: Any,
    providers: _Providers,
    index_enabled: bool,
) -> FormatResult:
    """parse → chunk → index → 3 запроса; все ошибки — в строку отчёта.

    Синхронная обёртка: ``chunk_document`` сам вызывает ``asyncio.run``,
    поэтому parse/chunk идут вне event loop, а индекс/поиск — внутри
    отдельного ``asyncio.run``.
    """

    owner = _owner_for(extension)
    fixture_path = fixture.path
    fixture_name = None if fixture_path is None else fixture_path.name

    if fixture_path is None:
        return FormatResult(
            extension=extension,
            status=STATUS_SKIPPED,
            reason=fixture.reason or "нет фикстуры",
            owner=_OWNER_FIXTURE,
            fixture=fixture_name,
        )

    started = time.perf_counter()
    try:
        bundle = parse_file(fixture_path)
    except Exception as exc:  # noqa: BLE001 - формат не должен ронять прогон
        return FormatResult(
            extension=extension,
            status=STATUS_DEGRADED,
            reason=_error_reason(exc, extension),
            owner=owner,
            fixture=fixture_name,
            parse_ms=(time.perf_counter() - started) * 1000.0,
            errors=(f"parse: {_human_error(exc)}",),
        )
    parse_ms = (time.perf_counter() - started) * 1000.0

    started = time.perf_counter()
    try:
        chunk_result = chunk_document(bundle.parsed, config, document_version=1)
    except Exception as exc:  # noqa: BLE001
        return FormatResult(
            extension=extension,
            status=STATUS_DEGRADED,
            reason=f"чанкинг не удался: {_human_error(exc)}",
            owner=owner,
            fixture=fixture_name,
            parse_ms=parse_ms,
            chunk_ms=(time.perf_counter() - started) * 1000.0,
            errors=(f"chunk: {_human_error(exc)}",),
        )
    chunk_ms = (time.perf_counter() - started) * 1000.0
    chunks = tuple(chunk_result.chunks)

    base: dict[str, Any] = {
        "extension": extension,
        "owner": owner,
        "fixture": fixture_name,
        "chunks": len(chunks),
        "parse_ms": parse_ms,
        "chunk_ms": chunk_ms,
        "block_types": _distribution(chunks),
    }

    if not chunks:
        return FormatResult(
            **base,
            status=STATUS_DEGRADED,
            reason="парсер вернул пустой документ (0 чанков)",
        )

    if not index_enabled:
        return FormatResult(
            **{**base, "owner": _OWNER_OPERATOR},
            status=STATUS_DEGRADED,
            reason="индексация и поиск отключены флагом --no-index",
        )

    if providers.error is not None:
        return FormatResult(
            **base,
            status=STATUS_DEGRADED,
            reason=f"модели недоступны: {providers.error}",
        )

    if bundle.markdown.strip() == "":
        return FormatResult(
            **base,
            status=STATUS_DEGRADED,
            reason="парсер вернул пустой Markdown",
        )

    return asyncio.run(
        _index_and_search(
            extension=extension,
            fixture=fixture,
            config=config,
            resolution=resolution,
            providers=providers,
            base=base,
            chunks=chunks,
            markdown=bundle.markdown,
            document_id=bundle.document_id,
        )
    )


async def _index_and_search(
    *,
    extension: str,
    fixture: Fixture,
    config: StandConfig,
    resolution: Any,
    providers: _Providers,
    base: Mapping[str, Any],
    chunks: Sequence[Any],
    markdown: str,
    document_id: Any,
) -> FormatResult:
    """Индексация в InMemory-индекс и три запроса по документу."""

    fixture_path = fixture.path
    assert fixture_path is not None  # гарантировано _run_format
    spec = collection_spec(resolution)
    index = InMemoryVectorIndex(resolution.collection, spec)
    chunk_repository = InMemoryChunkRepository()
    try:
        await chunk_repository.create_many(list(chunks))
    except Exception as exc:  # noqa: BLE001
        return FormatResult(
            **base,
            status=STATUS_DEGRADED,
            reason=f"не удалось подготовить чанки для поиска: {_human_error(exc)}",
            errors=(f"chunks: {_human_error(exc)}",),
        )

    scope = _search_scope(resolution, document_id)
    started = time.perf_counter()
    try:
        index_result = await build_index(
            chunks,
            index=index,
            embedding=providers.embedding,
            sparse=providers.sparse,
            spec=spec,
            scope=scope,
            config_hash=resolution.config_hash,
            dense_model_id=config.dense_model_id,
            sparse_model_id=config.sparse_model_id,
            filename=fixture_path.name,
            mime_type=None,
        )
    except Exception as exc:  # noqa: BLE001
        return FormatResult(
            **base,
            status=STATUS_DEGRADED,
            reason=f"индексация не удалась: {_human_error(exc)}",
            index_ms=(time.perf_counter() - started) * 1000.0,
            errors=(f"index: {_human_error(exc)}",),
        )
    index_ms = (time.perf_counter() - started) * 1000.0

    from bear.application.search import SearchService

    search_service = SearchService(
        embedding=providers.embedding,
        sparse=providers.sparse,
        reranker=None,
        index=index,
        chunks=chunk_repository,
        auth=AllowAllAuthorization(),
    )
    queries = _queries_for(markdown)
    rows, search_errors = await _search_queries(
        search_service=search_service,
        user=synthetic_user(),
        scope=scope,
        queries=queries,
    )

    latencies = [
        float(row["total_ms"])
        for row in rows
        if isinstance(row.get("total_ms"), (int, float))
    ]
    search_ms = statistics.median(latencies) if latencies else None
    search_p95 = (
        sorted(latencies)[max(0, round(0.95 * (len(latencies) - 1)))]
        if latencies
        else None
    )
    hits = sum(int(row.get("results") or 0) for row in rows)

    errors = (*search_errors,)
    if search_errors:
        return FormatResult(
            **base,
            status=STATUS_DEGRADED,
            reason=f"поиск завершился ошибкой: {search_errors[0]}",
            points=int(index_result.written),
            index_ms=index_ms,
            search_ms=search_ms,
            search_p95_ms=search_p95,
            queries=rows,
            errors=errors,
        )

    if hits == 0:
        return FormatResult(
            **base,
            status=STATUS_DEGRADED,
            reason="индекс построен, но поиск не вернул результатов",
            points=int(index_result.written),
            index_ms=index_ms,
            search_ms=search_ms,
            search_p95_ms=search_p95,
            queries=rows,
        )

    return FormatResult(
        **base,
        status=STATUS_OK,
        points=int(index_result.written),
        index_ms=index_ms,
        search_ms=search_ms,
        search_p95_ms=search_p95,
        queries=rows,
    )


# ----------------------------------------------------------------------
# Отчёт
# ----------------------------------------------------------------------


def _format_ms(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{float(value):.1f}"


@dataclass(frozen=True, slots=True)
class AcceptanceReport:
    """Итог прогона: конфигурация + строки по расширениям."""

    report_date: date
    generated_at: datetime
    config: Mapping[str, Any]
    config_hash: str
    collection: str
    run_id: str
    chunking: str
    flags: Mapping[str, bool]
    results: tuple[FormatResult, ...]

    @property
    def counts(self) -> dict[str, int]:
        counts = {STATUS_OK: 0, STATUS_DEGRADED: 0, STATUS_SKIPPED: 0}
        for result in self.results:
            counts[result.status] = counts.get(result.status, 0) + 1
        return counts

    @property
    def ok(self) -> bool:
        return all(
            result.ok or result.status == STATUS_SKIPPED
            for result in self.results
        )

    def to_record(self) -> dict[str, Any]:
        return {
            "report_date": self.report_date.isoformat(),
            "generated_at": self.generated_at.isoformat(),
            "config": dict(self.config),
            "config_hash": self.config_hash,
            "collection": self.collection,
            "run_id": self.run_id,
            "chunking": self.chunking,
            "flags": dict(self.flags),
            "summary": self.counts,
            "formats": [result.to_record() for result in self.results],
        }

    def fingerprint(self) -> dict[str, Any]:
        """Воспроизводимая часть отчёта: без таймингов и timestamp.

        ``config``/``date`` + статусы, причины, число чанков/точек и запросы —
        ровно то, что не должно меняться между прогонами на тех же моделях.
        """

        stable_queries = tuple(
            (row.get("query"), row.get("results"))
            for result in self.results
            for row in result.queries
        )
        return {
            "report_date": self.report_date.isoformat(),
            "config": dict(self.config),
            "config_hash": self.config_hash,
            "collection": self.collection,
            "run_id": self.run_id,
            "chunking": self.chunking,
            "flags": dict(self.flags),
            "summary": self.counts,
            "formats": [
                {
                    "extension": result.extension,
                    "status": result.status,
                    "reason": result.reason,
                    "owner": result.owner,
                    "chunks": result.chunks,
                    "points": result.points,
                    "block_types": dict(result.block_types),
                }
                for result in self.results
            ],
            "queries": stable_queries,
        }

    def to_markdown(self) -> str:
        counts = self.counts
        lines = [
            f"# Приёмка форматов — {self.report_date.isoformat()}",
            "",
            f"- **config_hash:** `{self.config_hash}`",
            f"- **collection:** `{self.collection}`",
            f"- **run_id:** `{self.run_id}`",
            (
                f"- **dense / sparse:** `{self.config.get('dense_model_id')}` / "
                f"`{self.config.get('sparse_model_id')}`"
            ),
            (
                f"- **чанкинг:** `{self.chunking}` "
                f"(chunk_size={self.config.get('chunk_size')}, "
                f"overlap={self.config.get('overlap')})"
            ),
            "- **флаги:** "
            + ", ".join(
                f"{name}={str(value).lower()}"
                for name, value in self.flags.items()
            ),
            f"- **сгенерирован:** {self.generated_at.isoformat()}",
            "",
            "## Сводка",
            "",
            "| status | count |",
            "|---|---|",
            f"| ok | {counts.get(STATUS_OK, 0)} |",
            f"| degraded | {counts.get(STATUS_DEGRADED, 0)} |",
            f"| skipped | {counts.get(STATUS_SKIPPED, 0)} |",
            f"| **всего** | **{len(self.results)}** |",
            "",
            "## Матрица",
            "",
            "| extension | status | reason | points | parse_ms | index_ms | search_ms |",
            "|---|---|---|---|---|---|---|",
        ]
        for result in self.results:
            reason = (result.reason or "").replace("|", "\\|")
            lines.append(
                f"| {result.extension} | {result.status} | {reason} | "
                f"{result.points} | {_format_ms(result.parse_ms)} | "
                f"{_format_ms(result.index_ms)} | {_format_ms(result.search_ms)} |"
            )
        lines.append("")

        problems = [result for result in self.results if not result.ok]
        if problems:
            lines.extend(["## Причины degraded/skipped", ""])
            for result in problems:
                lines.append(
                    f"- `{result.extension}` — **{result.status}** "
                    f"({result.owner or '—'}): {result.reason or '—'}"
                )
            lines.append("")

        details = [result for result in self.results if result.chunks]
        if details:
            lines.extend(["## Детали по форматам", ""])
            for result in details:
                lines.append(
                    f"### `{result.extension}` — {result.status}"
                )
                lines.append("")
                lines.append(f"- чанков: {result.chunks}, точек: {result.points}")
                if result.block_types:
                    distribution = ", ".join(
                        f"{name}={count}"
                        for name, count in result.block_types.items()
                    )
                    lines.append(f"- block_type: {distribution}")
                if result.chunk_ms is not None:
                    lines.append(f"- chunk_ms: {_format_ms(result.chunk_ms)}")
                if result.search_p95_ms is not None:
                    lines.append(f"- search_p95_ms: {_format_ms(result.search_p95_ms)}")
                for row in result.queries:
                    lines.append(
                        f"- запрос `{row.get('query')}`: "
                        f"{row.get('results')} результатов, "
                        f"{_format_ms(row.get('total_ms'))} мс"
                    )
                for error in result.errors:
                    lines.append(f"- ошибка: {error}")
                lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    def write(self, reports_dir: str | Path = DEFAULT_REPORTS_DIR) -> tuple[Path, Path]:
        directory = Path(reports_dir)
        directory.mkdir(parents=True, exist_ok=True)
        stem = f"acceptance-{self.report_date.isoformat()}"
        markdown_path = directory / f"{stem}.md"
        json_path = directory / f"{stem}.json"
        markdown_path.write_text(self.to_markdown(), encoding="utf-8")
        json_path.write_text(
            json.dumps(self.to_record(), ensure_ascii=False, indent=2, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        return markdown_path, json_path


# ----------------------------------------------------------------------
# Прогон
# ----------------------------------------------------------------------


def _ordered_extensions(
    extensions: Sequence[str] | None,
    *,
    skip_images: bool,
) -> tuple[str, ...]:
    supported = supported_extensions()
    if extensions is None:
        selected = supported
    else:
        wanted: list[str] = []
        known = set(supported)
        for raw in extensions:
            for part in str(raw).split(","):
                ext = part.strip().lower()
                if not ext:
                    continue
                if not ext.startswith("."):
                    ext = f".{ext}"
                if ext not in known:
                    raise UsageError(
                        f"неизвестное расширение {ext!r}; поддерживаются: "
                        + ", ".join(supported)
                    )
                if ext not in wanted:
                    wanted.append(ext)
        selected = tuple(wanted)
    if skip_images:
        selected = tuple(ext for ext in selected if ext not in IMAGE_EXTENSIONS)
    return selected


def _stub_config(manifest: ModelManifest) -> StandConfig:
    sparse_ids = {
        entry.id
        for entry in manifest.models
        if entry.role.value == "sparse" and entry.provider in {"lexical", "stub"}
    }
    sparse_id = "lexical" if "lexical" in sparse_ids else next(iter(sorted(sparse_ids)), "lexical")
    return StandConfig(
        dense_model_id="stub",
        sparse_model_id=sparse_id,
        rerank_model_id=None,
        chunking_strategy="recursive",
        chunk_size=200,
        overlap=50,
    )


def run_acceptance(
    *,
    extensions: Sequence[str] | None = None,
    skip_images: bool = False,
    no_index: bool = False,
    all_formats: bool = False,
    stub_models: bool = False,
    chunking: str = "recursive",
    input_dir: str | Path = DEFAULT_INPUT_DIR,
    fixtures_dir: str | Path = DEFAULT_FIXTURES_DIR,
    report_date: date | None = None,
    manifest: ModelManifest | None = None,
    config: StandConfig | None = None,
) -> AcceptanceReport:
    """Прогоняет матрицу форматов и возвращает отчёт (файлы не пишет).

    Без ``--only`` и ``--all-formats`` в матрицу попадают только форматы,
    для которых есть или создаётся фикстура (быстрый прогон). Явный
    ``all_formats=True`` включает все 17 расширений, недоступные попадут
    в отчёт как ``skipped`` с причиной.
    """

    selected = _ordered_extensions(extensions, skip_images=skip_images)
    manifest = manifest or load_manifest()
    if config is not None:
        base_config = config
    elif stub_models:
        base_config = _stub_config(manifest)
    else:
        base_config = default_config(manifest)
    if base_config.chunking_strategy != chunking:
        base_config = StandConfig(
            dense_model_id=base_config.dense_model_id,
            sparse_model_id=base_config.sparse_model_id,
            rerank_model_id=base_config.rerank_model_id,
            chunking_strategy=chunking,
            chunk_size=base_config.chunk_size,
            overlap=base_config.overlap,
            threshold=base_config.threshold,
            sparse_top_terms=base_config.sparse_top_terms,
        )

    resolution = resolve_config(base_config, manifest)
    providers = _resolve_providers(base_config, manifest)

    prepared: list[tuple[str, Fixture]] = [
        (
            extension,
            ensure_fixture(
                extension,
                input_dir=input_dir,
                fixtures_dir=fixtures_dir,
            ),
        )
        for extension in selected
    ]
    if extensions is None and not all_formats:
        prepared = [(ext, fixture) for ext, fixture in prepared if fixture.available]

    results: list[FormatResult] = []
    for extension, fixture in prepared:
        results.append(
            _run_format(
                extension,
                fixture=fixture,
                config=base_config,
                resolution=resolution,
                providers=providers,
                index_enabled=not no_index,
            )
        )

    report_config = {
        "dense_model_id": base_config.dense_model_id,
        "sparse_model_id": base_config.sparse_model_id,
        "rerank_model_id": base_config.rerank_model_id,
        "chunk_size": int(base_config.chunk_size),
        "overlap": int(base_config.overlap),
        "threshold": base_config.threshold,
        "sparse_top_terms": int(base_config.sparse_top_terms),
    }
    return AcceptanceReport(
        report_date=report_date or datetime.now(UTC).date(),
        generated_at=datetime.now(UTC),
        config=report_config,
        config_hash=resolution.config_hash,
        collection=resolution.collection,
        run_id=resolution.run_id,
        chunking=chunking,
        flags={
            "all_formats": bool(all_formats),
            "skip_images": bool(skip_images),
            "no_index": bool(no_index),
            "stub_models": bool(stub_models),
        },
        results=tuple(results),
    )


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m stand.scripts.acceptance",
        description=(
            "Матрица приёмки всех форматов rag_parser: parse → chunk → "
            "index (InMemory) → 3 запроса. Отчёт в stand/reports/."
        ),
    )
    parser.add_argument(
        "--all-formats",
        action="store_true",
        help="явно включить все расширения rag_parser (по умолчанию тоже все)",
    )
    parser.add_argument(
        "--only",
        action="append",
        metavar="EXT",
        help="ограничить форматы: .md,.txt (можно повторять)",
    )
    parser.add_argument(
        "--skip-images",
        action="store_true",
        help="пропустить .png/.jpg/.jpeg (быстрый прогон без Docling)",
    )
    parser.add_argument(
        "--no-index",
        action="store_true",
        help="только parse+chunk; индекс и поиск не выполняются",
    )
    parser.add_argument(
        "--stub-models",
        action="store_true",
        help="dense=stub, sparse=lexical, rerank=off (offline, без весов)",
    )
    parser.add_argument(
        "--chunking",
        choices=("recursive", "fixed"),
        default="recursive",
        help="стратегия чанкинга (fixed → token), по умолчанию recursive",
    )
    parser.add_argument(
        "--input-dir",
        default=str(DEFAULT_INPUT_DIR),
        help="каталог исходных файлов (по умолчанию input/)",
    )
    parser.add_argument(
        "--fixtures-dir",
        default=str(DEFAULT_FIXTURES_DIR),
        help="каталог для сгенерированных фикстур",
    )
    parser.add_argument(
        "--reports-dir",
        default=str(DEFAULT_REPORTS_DIR),
        help="каталог отчётов (по умолчанию stand/reports/)",
    )
    parser.add_argument(
        "--date",
        default=None,
        metavar="YYYY-MM-DD",
        help="дата в имени отчёта (по умолчанию сегодня, UTC)",
    )
    return parser


def _parse_date(value: str | None) -> date | None:
    if value is None:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise UsageError(f"--date: ожидается YYYY-MM-DD, получено {value!r}") from exc


def main(
    argv: Sequence[str] | None = None,
    *,
    stdout: Any | None = None,
    stderr: Any | None = None,
) -> int:
    out = stdout or sys.stdout
    err = stderr or sys.stderr
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
        report_date = _parse_date(args.date)
        report = run_acceptance(
            extensions=args.only,
            skip_images=bool(args.skip_images),
            no_index=bool(args.no_index),
            all_formats=bool(args.all_formats),
            stub_models=bool(args.stub_models),
            chunking=str(args.chunking),
            input_dir=args.input_dir,
            fixtures_dir=args.fixtures_dir,
            report_date=report_date,
        )
    except UsageError as exc:
        print(f"acceptance: {exc}", file=err)
        return EXIT_USAGE
    except Exception as exc:  # noqa: BLE001 - CLI не печатает traceback
        print(f"acceptance: ошибка прогона: {_human_error(exc)}", file=err)
        return EXIT_FAILED

    markdown_path, json_path = report.write(args.reports_dir)
    counts = report.counts
    print(f"форматов: {len(report.results)}", file=out)
    print(
        f"статусы: ok={counts.get(STATUS_OK, 0)}, "
        f"degraded={counts.get(STATUS_DEGRADED, 0)}, "
        f"skipped={counts.get(STATUS_SKIPPED, 0)}",
        file=out,
    )
    print(f"markdown: {markdown_path}", file=out)
    print(f"json: {json_path}", file=out)
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover - точка входа CLI
    raise SystemExit(main())
