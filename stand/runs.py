"""Локальное хранилище прогонов стенда (REQ-S14, REQ-S15).

Структура::

    stand/runs/<run_id>/
        run.json
        document.md
        chunks.jsonl
        searches/<n>.json
        report.md

Модуль не ходит в Qdrant и не требует Streamlit. Все записи проходят через
:func:`redact_secrets` и :func:`json_safe`, поэтому ``run.json`` валиден и не
содержит паролей/токенов/URL с credentials. ``run_id`` — UUID, что исключает
выход за пределы ``stand/runs/``.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from uuid import UUID

from bear.domain.errors import ConfigurationError, NotFoundError, ValidationError

__all__ = [
    "CHUNKS_FILE",
    "DEFAULT_RUNS_DIR",
    "DOCUMENT_FILE",
    "REPORT_FILE",
    "RUN_FILE",
    "SEARCHES_DIR",
    "ComparisonRow",
    "RunMetrics",
    "RunSummary",
    "compare_runs",
    "delete_run",
    "list_runs",
    "list_searches",
    "load_run",
    "normalize_run_id",
    "read_chunks",
    "read_document",
    "read_report",
    "read_search",
    "redact_secrets",
    "run_metrics",
    "run_path",
    "save_run",
    "write_chunks",
    "write_document",
    "write_report",
    "write_search",
]

RUN_FILE = "run.json"
DOCUMENT_FILE = "document.md"
CHUNKS_FILE = "chunks.jsonl"
SEARCHES_DIR = "searches"
REPORT_FILE = "report.md"

DEFAULT_RUNS_DIR = Path(__file__).resolve().parent / "runs"

_SECRET_EXACT = frozenset(
    {
        "token",
        "password",
        "passwd",
        "secret",
        "api_key",
        "apikey",
        "access_key",
        "secret_key",
        "private_key",
        "authorization",
        "credential",
        "credentials",
        "dsn",
        "database_url",
        "redis_url",
    }
)
_SECRET_SUFFIXES = (
    "_password",
    "_passwd",
    "_secret",
    "_token",
    "_api_key",
    "_access_key",
    "_secret_key",
    "_private_key",
)
_SECRET_PARTS = frozenset({"password", "passwd", "secret", "credential", "credentials"})


def normalize_run_id(value: str) -> str:
    """Проверяет ``run_id`` как UUID и возвращает каноническую строку.

    ``run_id`` одновременно является ``space_id`` стенда; SearchService
    требует UUID, поэтому произвольные строки и path traversal запрещены.
    """

    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError("run_id must be a non-empty UUID string")
    try:
        return str(UUID(value.strip()))
    except (TypeError, ValueError, AttributeError) as exc:
        raise ConfigurationError("run_id must be a valid UUID") from exc


def _runs_root(runs_dir: str | Path | None = None) -> Path:
    return Path(runs_dir) if runs_dir is not None else DEFAULT_RUNS_DIR


def run_path(run_id: str, runs_dir: str | Path | None = None) -> Path:
    """Каталог прогона; после :func:`normalize_run_id` обход путей невозможен."""

    return _runs_root(runs_dir) / normalize_run_id(run_id)


# ----------------------------------------------------------------------
# Секреты и JSON
# ----------------------------------------------------------------------


def _is_secret_key(key: str) -> bool:
    normalized = re.sub(r"[^a-z0-9_]+", "_", str(key).strip().lower()).strip("_")
    if normalized in _SECRET_EXACT:
        return True
    if normalized.endswith(_SECRET_SUFFIXES):
        return True
    parts = frozenset(part for part in normalized.split("_") if part)
    return bool(parts & _SECRET_PARTS)


def _redact_url(value: str) -> str:
    try:
        parsed = urlsplit(value)
    except ValueError:
        return value
    if not parsed.scheme or not parsed.netloc:
        return value
    host = parsed.hostname or ""
    port = f":{parsed.port}" if parsed.port else ""
    if parsed.username:
        netloc = f"***@{host}{port}"
    else:
        netloc = parsed.netloc
    query = parsed.query
    if query:
        pairs = parse_qsl(query, keep_blank_values=True)
        query = urlencode(
            [(key, "***" if _is_secret_key(key) else value) for key, value in pairs]
        )
    return urlunsplit((parsed.scheme, netloc, parsed.path, query, parsed.fragment))


def redact_secrets(value: Any) -> Any:
    """Возвращает копию структуры без секретных ключей и credentials в URL.

    Ключ ``token_count`` не является секретом: сравнение идёт по точному
    имени, суффиксу или отдельным словам, а не по подстроке ``token``.
    """

    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if _is_secret_key(key):
                continue
            result[str(key)] = redact_secrets(item)
        return result
    if isinstance(value, (list, tuple, set, frozenset)):
        return [redact_secrets(item) for item in value]
    if isinstance(value, str):
        return _redact_url(value)
    return value


def _json_default(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"object of type {type(value).__name__} is not JSON serializable")


def _sanitize_json(value: Any) -> Any:
    """Санирует non-finite float в 0.0 (REQ-R4) и рекурсивно копирует структуру."""

    if isinstance(value, float):
        return value if math.isfinite(value) else 0.0
    if isinstance(value, Mapping):
        return {str(key): _sanitize_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_sanitize_json(item) for item in value]
    return value


def json_safe(value: Any) -> Any:
    """JSON-совместимая копия: dataclass/UUID/Enum/дата + finite floats."""

    # Сначала приводим dataclass/UUID/Enum к JSON-типам (allow_nan=True нужен,
    # чтобы NaN/Infinity дожили до санитайзера), затем чистим non-finite (REQ-R4).
    normalized = json.loads(
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=True,
            default=_json_default,
        )
    )
    return _sanitize_json(normalized)


def _json_text(value: Any) -> str:
    payload = json_safe(redact_secrets(value))
    return json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        indent=2,
        sort_keys=True,
    )


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _ensure_run_dir(run_id: str, runs_dir: str | Path | None) -> Path:
    directory = run_path(run_id, runs_dir)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


# ----------------------------------------------------------------------
# run.json
# ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RunSummary:
    run_id: str
    collection: str
    config_hash: str
    updated_at: str
    document: str
    points: int
    searches: int
    stale: bool


def save_run(
    record: Mapping[str, Any],
    runs_dir: str | Path | None = None,
) -> Path:
    """Пишет ``run.json`` атомарно; секреты вычищаются до сериализации."""

    if not isinstance(record, Mapping):
        raise ValidationError("run record must be a mapping")
    run_id = normalize_run_id(str(record.get("run_id", "")))
    directory = _ensure_run_dir(run_id, runs_dir)
    path = directory / RUN_FILE
    _atomic_write(path, _json_text(record))
    return path


def load_run(
    run_id: str,
    runs_dir: str | Path | None = None,
) -> dict[str, Any]:
    path = run_path(run_id, runs_dir) / RUN_FILE
    if not path.is_file():
        raise NotFoundError(f"run {normalize_run_id(run_id)} not found")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValidationError(f"run {run_id} has invalid run.json") from exc
    if not isinstance(data, dict):
        raise ValidationError(f"run {run_id} has invalid run.json")
    return data


def list_runs(runs_dir: str | Path | None = None) -> tuple[RunSummary, ...]:
    """Список прогонов, новые сверху; битые каталоги пропускаются."""

    root = _runs_root(runs_dir)
    if not root.is_dir():
        return ()
    summaries: list[RunSummary] = []
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        try:
            record = load_run(entry.name, runs_dir)
        except (ConfigurationError, NotFoundError, ValidationError):
            continue
        summaries.append(_summary(record, entry.name, runs_dir))
    return tuple(sorted(summaries, key=lambda item: (item.updated_at, item.run_id), reverse=True))


def _summary(
    record: Mapping[str, Any],
    run_id: str,
    runs_dir: str | Path | None,
) -> RunSummary:
    document = record.get("document")
    filename = ""
    if isinstance(document, Mapping):
        filename = str(document.get("filename", ""))
    index = record.get("index")
    points = int(index.get("points", 0)) if isinstance(index, Mapping) else 0
    searches = len(list_searches(run_id, runs_dir))
    return RunSummary(
        run_id=str(record.get("run_id", run_id)),
        collection=str(record.get("collection", "")),
        config_hash=str(record.get("config_hash", "")),
        updated_at=str(record.get("updated_at", record.get("created_at", ""))),
        document=filename,
        points=points,
        searches=searches,
        stale=bool(record.get("stale", False)),
    )


def delete_run(run_id: str, runs_dir: str | Path | None = None) -> bool:
    """Удаляет каталог прогона; Qdrant-коллекция не затрагивается."""

    directory = run_path(run_id, runs_dir)
    if not directory.is_dir():
        return False
    shutil.rmtree(directory)
    return True


# ----------------------------------------------------------------------
# document.md / chunks.jsonl / report.md
# ----------------------------------------------------------------------


def write_document(
    run_id: str,
    markdown: str,
    runs_dir: str | Path | None = None,
) -> Path:
    directory = _ensure_run_dir(run_id, runs_dir)
    path = directory / DOCUMENT_FILE
    _atomic_write(path, str(markdown))
    return path


def read_document(run_id: str, runs_dir: str | Path | None = None) -> str:
    path = run_path(run_id, runs_dir) / DOCUMENT_FILE
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8")


def write_chunks(
    run_id: str,
    chunks: Iterable[Mapping[str, Any]],
    runs_dir: str | Path | None = None,
) -> Path:
    """Пишет ``chunks.jsonl``: одна строка — один чанк, без секретов."""

    directory = _ensure_run_dir(run_id, runs_dir)
    lines: list[str] = []
    for chunk in chunks:
        if not isinstance(chunk, Mapping):
            raise ValidationError("each chunk must be a mapping")
        lines.append(_json_text(chunk).replace("\n", " "))
    path = directory / CHUNKS_FILE
    _atomic_write(path, "\n".join(lines) + ("\n" if lines else ""))
    return path


def read_chunks(
    run_id: str,
    runs_dir: str | Path | None = None,
) -> tuple[dict[str, Any], ...]:
    path = run_path(run_id, runs_dir) / CHUNKS_FILE
    if not path.is_file():
        return ()
    chunks: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            value = json.loads(line)
            if isinstance(value, dict):
                chunks.append(value)
    except (OSError, ValueError) as exc:
        raise ValidationError(f"run {run_id} has invalid chunks.jsonl") from exc
    return tuple(chunks)


def write_report(
    run_id: str,
    markdown: str,
    runs_dir: str | Path | None = None,
) -> Path:
    directory = _ensure_run_dir(run_id, runs_dir)
    path = directory / REPORT_FILE
    _atomic_write(path, str(markdown))
    return path


def read_report(run_id: str, runs_dir: str | Path | None = None) -> str:
    path = run_path(run_id, runs_dir) / REPORT_FILE
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8")


# ----------------------------------------------------------------------
# searches/<n>.json
# ----------------------------------------------------------------------


def write_search(
    run_id: str,
    sequence: int,
    payload: Mapping[str, Any],
    runs_dir: str | Path | None = None,
) -> Path:
    if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 1:
        raise ValidationError("search sequence must be a positive integer")
    if not isinstance(payload, Mapping):
        raise ValidationError("search payload must be a mapping")
    directory = _ensure_run_dir(run_id, runs_dir) / SEARCHES_DIR
    path = directory / f"{sequence}.json"
    _atomic_write(path, _json_text(payload))
    return path


def list_searches(
    run_id: str,
    runs_dir: str | Path | None = None,
) -> tuple[int, ...]:
    directory = run_path(run_id, runs_dir) / SEARCHES_DIR
    if not directory.is_dir():
        return ()
    numbers: list[int] = []
    for entry in directory.iterdir():
        if entry.is_file() and entry.suffix == ".json" and entry.stem.isdigit():
            numbers.append(int(entry.stem))
    return tuple(sorted(numbers))


def read_search(
    run_id: str,
    sequence: int,
    runs_dir: str | Path | None = None,
) -> dict[str, Any]:
    path = run_path(run_id, runs_dir) / SEARCHES_DIR / f"{int(sequence)}.json"
    if not path.is_file():
        raise NotFoundError(f"search {sequence} not found for run {run_id}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValidationError(f"search {sequence} has invalid JSON") from exc
    if not isinstance(data, dict):
        raise ValidationError(f"search {sequence} has invalid JSON")
    return data


# ----------------------------------------------------------------------
# Метрики и сравнение
# ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RunMetrics:
    points: int
    p50_ms: float | None
    p95_ms: float | None


@dataclass(frozen=True, slots=True)
class ComparisonRow:
    metric: str
    left: Any
    right: Any


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(item) for item in values)
    rank = max(1, math.ceil(percentile / 100.0 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def _search_totals(searches: Sequence[Mapping[str, Any]]) -> list[float]:
    totals: list[float] = []
    for search in searches:
        timings = search.get("timings")
        if not isinstance(timings, Mapping):
            continue
        value = timings.get("total_ms")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            number = float(value)
            if math.isfinite(number):
                totals.append(number)
    return totals


def _top_chunk_ids(search: Mapping[str, Any]) -> tuple[str, ...]:
    results = search.get("results")
    identifiers: list[str] = []
    if isinstance(results, (list, tuple)):
        for result in results[:10]:
            if isinstance(result, Mapping) and result.get("chunk_id") is not None:
                identifiers.append(str(result["chunk_id"]))
    return tuple(identifiers)


def _latest_search(searches: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    return searches[-1] if searches else None


def run_metrics(
    record: Mapping[str, Any],
    searches: Sequence[Mapping[str, Any]] = (),
) -> RunMetrics:
    """points + p50/p95 ``total_ms`` по поискам прогона."""

    index = record.get("index")
    points = int(index.get("points", 0)) if isinstance(index, Mapping) else 0
    totals = _search_totals(searches)
    return RunMetrics(
        points=points,
        p50_ms=_percentile(totals, 50),
        p95_ms=_percentile(totals, 95),
    )


def _overlap(left: Sequence[str], right: Sequence[str]) -> float | None:
    left_top = tuple(left[:10])
    right_top = tuple(right[:10])
    if not left_top or not right_top:
        return None
    union = set(left_top) | set(right_top)
    if not union:
        return None
    return len(set(left_top) & set(right_top)) / float(len(union))


def compare_runs(
    left: Mapping[str, Any],
    left_searches: Sequence[Mapping[str, Any]],
    right: Mapping[str, Any],
    right_searches: Sequence[Mapping[str, Any]],
) -> tuple[ComparisonRow, ...]:
    """Сравнение двух прогонов по points, p50/p95 и top-10 overlap."""

    left_metrics = run_metrics(left, left_searches)
    right_metrics = run_metrics(right, right_searches)
    left_latest = _latest_search(left_searches)
    right_latest = _latest_search(right_searches)
    overlap = _overlap(
        () if left_latest is None else _top_chunk_ids(left_latest),
        () if right_latest is None else _top_chunk_ids(right_latest),
    )
    return (
        ComparisonRow("points", left_metrics.points, right_metrics.points),
        ComparisonRow("p50_ms", left_metrics.p50_ms, right_metrics.p50_ms),
        ComparisonRow("p95_ms", left_metrics.p95_ms, right_metrics.p95_ms),
        ComparisonRow("top10_overlap", overlap, overlap),
    )
