"""Извлечение Markdown и дерева корпуса (REQ-2, REQ-16, B-E6, B-E7).

Модуль прогоняет документы ``manifest.json`` через два маршрута:

* **dedoc** (все не-PDF форматы) — :class:`DedocParser` импортируется лениво
  внутри :func:`extract_dedoc`; ``TEMP_DIR``/``DEDOC_OUTPUT_DIR`` выставляются
  в ``eval/.cache`` **до** импорта ``rag_parser.core.config``, а подкласс с
  no-op :meth:`save_results` не пишет в ``rag_parser/output/`` (research §3.3);
* **PDF subprocess** (B-E6) — :mod:`eval.datasets.pdf_worker` запускается
  интерпретатором ``sys.executable`` (тот же 3.12-venv, где установлен Docling;
  переопределяется ``EVAL_PDF_PYTHON``); обмен — только через JSON-файл,
  PDF-воркер не импортируется в eval-процесс.

Артефакты одного документа::

    extracted/<document_id>.md
    extracted/<document_id>.tree.json
    extracted/<document_id>.meta.json

``meta.json`` — маркер готовности: warm-прогон пропускает документ, если
``status == "ok"`` и ``source_sha256`` совпадает с манифестом (``--force``
переопределяет). Ошибка документа **не прерывает** прогон (REQ-16): запись
уходит в ``failures.jsonl``, документ помечается ``failed``/``skipped``,
а остальные продолжают обрабатываться.

Идентификатор документа берётся из манифеста (``uuid5`` от sha256, B-E7) и
не зависит от случайного ``ParseResult.document_id``. Хеши артефактов
считаются по содержимому, поэтому два cold-прогона дают одинаковые
``markdown_sha256``/``tree_sha256``.

Сеть, веса и Qdrant не используются: парсинг только локальных файлов.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from eval.config import EVAL_ROOT, canonical_json
from eval.errors import EvalConfigError, EvalDataError
from eval.io.jsonl import read_json, write_json, write_jsonl

__all__ = [
    "DEFAULT_PDF_PYTHON",
    "DEFAULT_PDF_TIMEOUT_S",
    "EXTRACT_SCHEMA_VERSION",
    "DocumentExtractionError",
    "ExtractedDocument",
    "extract_corpus",
    "extract_dedoc",
    "extract_pdf",
    "pdf_python_path",
    "sanitize_message",
]

#: Версия схемы ``meta.json``; растёт при несовместимых правках.
EXTRACT_SCHEMA_VERSION: Final[int] = 1

#: Корень репозитория: ``eval/datasets/extract.py`` → ``eval`` → корень.
REPO_ROOT: Final[Path] = EVAL_ROOT.parent

#: Кэш по умолчанию (gitignored ``eval/.cache/``, B-E3).
DEFAULT_CACHE_DIR: Final[Path] = EVAL_ROOT / ".cache"

#: Интерпретатор для PDF-воркера (B-E6): текущий процесс, т.к. Docling стоит
#: в том же 3.12-venv. Переопределяется ``EVAL_PDF_PYTHON``.
DEFAULT_PDF_PYTHON: Final[Path] = Path(sys.executable)

#: Таймаут одного PDF-воркера (research §5: худший файл — единицы минут).
DEFAULT_PDF_TIMEOUT_S: Final[float] = 1800.0

#: Код выхода воркера, означающий «Docling недоступен» (не ``failed``).
PDF_EXIT_DOCLING_MISSING: Final[int] = 3

#: Имя файла инцидентов в каталоге артефактов.
FAILURES_FILE: Final[str] = "failures.jsonl"

#: Ошибки отсутствующей зависимости: документ ``skipped``, не ``failed``.
SKIPPED_ERROR_TYPES: Final[frozenset[str]] = frozenset(
    {"docling_not_installed", "dedoc_not_installed"}
)

#: Сколько последних символов stderr сохранять в сообщении об ошибке.
_STDERR_TAIL_LIMIT: Final[int] = 2048

#: Максимум символов в ``failures.jsonl.message``.
_MESSAGE_LIMIT: Final[int] = 2048

#: Абсолютные пути в сообщениях (Security NFR: без путей в артефактах).
_ABSOLUTE_PATH_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:[A-Za-z]:\\[^\s\"']+|(?<![:/\w.])/[^\s\"':;,]+)"
)


class DocumentExtractionError(Exception):
    """Ошибка извлечения одного документа с машиночитаемым ``error_type``.

    Attributes:
        error_type: тип инцидента для ``meta.json``/``failures.jsonl``.
        message: санитизированное сообщение (без путей и трейсбеков).
        skipped: ``True`` для отсутствующей зависимости — документ помечается
            ``skipped``, а не ``failed`` (B-E6: нулями не маскировать).
        versions: частичные версии парсеров, если воркер успел их сообщить.
    """

    def __init__(
        self,
        error_type: str,
        message: str,
        *,
        skipped: bool = False,
        versions: Mapping[str, str | None] | None = None,
    ) -> None:
        clean = sanitize_message(message)
        super().__init__(clean)
        self.error_type = error_type
        self.message = clean
        self.skipped = skipped
        self.versions: dict[str, str | None] = dict(versions or {})


@dataclass(frozen=True, slots=True)
class ExtractedDocument:
    """Результат парсинга одного документа (без записи артефактов).

    ``versions`` — версии парсеров конкретного маршрута: ``dedoc``,
    ``docling`` и ``python`` интерпретатора, выполнявшего парсинг.
    """

    markdown: str
    tree: dict[str, Any] | None
    versions: Mapping[str, str | None] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()


def sanitize_message(message: object, *, limit: int = _MESSAGE_LIMIT) -> str:
    """Убирает абсолютные пути и лишние пробелы из сообщения.

    Трейсбеки и полные тексты внешних библиотек в артефакты не попадают:
    сообщение схлопывается в одну строку, абсолютные пути заменяются на
    ``<path>``, хвост длиннее ``limit`` обрезается.
    """
    text = " ".join(str(message).replace("\x00", " ").split())
    text = _ABSOLUTE_PATH_RE.sub("<path>", text)
    if len(text) > limit:
        text = text[-limit:]
    return text


def _sha256_file(path: Path) -> str:
    """SHA-256 содержимого файла, потоково (без чтения целиком)."""
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise DocumentExtractionError(
            "source_unreadable", f"cannot read source file {path.name!r}"
        ) from exc
    return digest.hexdigest()


def _write_text_atomic(path: Path, text: str) -> None:
    """Атомарная запись UTF-8 текста (``.tmp`` + ``os.replace``)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor, tmp_name = tempfile.mkstemp(
            dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
        )
    except OSError as exc:
        raise EvalDataError(f"cannot create temporary file for {target.name!r}") from exc
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(text.encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, target)
    except OSError as exc:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise EvalDataError(f"cannot write {target.name!r} atomically") from exc
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _dedoc_cache_dirs(cache_dir: Path) -> tuple[Path, Path]:
    """Каталоги ``TEMP_DIR`` и ``DEDOC_OUTPUT_DIR`` внутри ``cache_dir``."""
    cache = Path(cache_dir)
    return cache / "temp", cache / "dedoc_output"


def _configure_dedoc_environment(cache_dir: Path) -> None:
    """Переопределяет env и singleton ``settings`` до/после импорта ``rag_parser``.

    ``Settings`` читает ``TEMP_DIR``/``DEDOC_OUTPUT_DIR`` при импорте
    ``rag_parser.core.config``. Переменные выставляются заранее; если модуль
    уже импортирован в этом процессе (pytest), значения принудительно
    обновляются у существующего singleton — иначе препроцессоры писали бы
    временные файлы в ``./temp``, а ``save_results`` — в ``rag_parser/output``.
    """
    temp_dir, output_dir = _dedoc_cache_dirs(cache_dir)
    os.environ["TEMP_DIR"] = str(temp_dir)
    os.environ["DEDOC_OUTPUT_DIR"] = str(output_dir)

    from rag_parser.core import config as parser_config

    parser_config.settings.TEMP_DIR = str(temp_dir)
    parser_config.settings.DEDOC_OUTPUT_DIR = str(output_dir)


def extract_dedoc(path: Path, cache_dir: Path) -> ExtractedDocument:
    """Парсит не-PDF документ штатным ``DedocParser`` без записи в прод-каталог.

    Args:
        path: исходный файл корпуса.
        cache_dir: каталог ``eval/.cache`` для временных файлов dedoc.

    Returns:
        Markdown, дерево (``DocumentNode.to_dict``) и версии dedoc/Python.

    Raises:
        DocumentExtractionError: пустой результат парсинга.
        DocumentParseError: ошибки dedoc/LibreOffice (пробрасываются как есть).
    """
    _configure_dedoc_environment(cache_dir)
    # Импорт строго после настройки env: singleton settings уже смотрит в кэш.
    from rag_parser.parsers.dedoc_parser import DedocParser, dedoc_version

    artifact_dir = Path(cache_dir) / "dedoc_output"

    class ExtractOnlyDedocParser(DedocParser):
        """``DedocParser`` с no-op ``save_results`` (research §3.3).

        ``parse()`` всегда вызывает ``save_results``; здесь он возвращает
        фиктивные пути, ничего не создавая. ``rag_parser/output/`` остаётся
        неизменным, а артефакты пишет сам харнесс.
        """

        def __init__(self) -> None:
            super().__init__()
            self._artifact_dir = artifact_dir

        def save_results(
            self, document_id: str, tree: dict[str, Any], markdown: str
        ) -> dict[str, Path]:
            return {
                "output_dir": self._artifact_dir,
                "raw_tree": self._artifact_dir / f"raw_dedoc_tree_{document_id}.json",
                "markdown": self._artifact_dir / f"parsed_{document_id}.md",
            }

    result = ExtractOnlyDedocParser().parse(Path(path))
    markdown = result.markdown
    if not isinstance(markdown, str) or not markdown.strip():
        raise DocumentExtractionError(
            "empty_markdown", "parser returned no Markdown text"
        )
    tree = result.tree.to_dict() if result.tree is not None else None
    return ExtractedDocument(
        markdown=markdown,
        tree=tree,
        versions={
            "dedoc": str(dedoc_version()),
            "docling": None,
            "python": _python_version(Path(sys.executable)),
        },
    )


def pdf_python_path(explicit: str | Path | None = None) -> Path:
    """Интерпретатор для PDF-воркера: аргумент → ``EVAL_PDF_PYTHON`` → ``sys.executable``."""
    if explicit is not None:
        return Path(explicit)
    from_env = os.environ.get("EVAL_PDF_PYTHON")
    return Path(from_env) if from_env else DEFAULT_PDF_PYTHON


def _python_version(python: Path) -> str | None:
    """Версия интерпретатора через короткий subprocess; ``None`` при сбое."""
    try:
        completed = subprocess.run(
            [str(python), "-c", "import sys;print(sys.version.split()[0])"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    version = completed.stdout.strip()
    return version or None


def _pdf_environment(cache_dir: Path) -> dict[str, str]:
    """Env воркера: offline-режим HF и временные каталоги внутри ``eval/.cache``."""
    temp_dir, output_dir = _dedoc_cache_dirs(cache_dir)
    environment = dict(os.environ)
    environment.update(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONIOENCODING": "utf-8",
            "TEMP_DIR": str(temp_dir),
            "DEDOC_OUTPUT_DIR": str(output_dir),
        }
    )
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{existing}" if existing else str(REPO_ROOT)
    )
    return environment


def _stderr_tail(stderr: str) -> str:
    """Хвост stderr ≤2 КБ, санитизированный для артефакта."""
    return sanitize_message(stderr.strip()[-_STDERR_TAIL_LIMIT:])


def extract_pdf(
    path: Path,
    cache_dir: Path,
    *,
    pdf_python: str | Path | None = None,
    timeout_s: float = DEFAULT_PDF_TIMEOUT_S,
) -> ExtractedDocument:
    """Извлекает PDF отдельным процессом (B-E6).

    Воркер (:mod:`eval.datasets.pdf_worker`) запускается интерпретатором
    ``sys.executable`` (тот же venv с Docling) и пишет результат в JSON-файл;
    обмен — только через файловую систему.

    Args:
        path: PDF-файл корпуса.
        cache_dir: каталог ``eval/.cache`` (временные файлы и result JSON).
        pdf_python: интерпретатор воркера; по умолчанию ``EVAL_PDF_PYTHON``
            или ``sys.executable``.
        timeout_s: таймаут одного файла (research §5: OCR-страница ~27 с).

    Returns:
        Markdown, дерево и версии docling/dedoc/Python воркера.

    Raises:
        DocumentExtractionError: интерпретатор/Docling недоступен (``skipped``),
            таймаут или ненулевой код воркера (``pdf_subprocess_failed``).
    """
    interpreter = pdf_python_path(pdf_python)
    if not interpreter.exists():
        raise DocumentExtractionError(
            "docling_not_installed",
            "pdf interpreter is not available (EVAL_PDF_PYTHON)",
            skipped=True,
            versions={"dedoc": None, "docling": None, "python": None},
        )

    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    worker = Path(__file__).with_name("pdf_worker.py")
    handle = tempfile.NamedTemporaryFile(
        dir=cache, prefix="pdf_result_", suffix=".json", delete=False
    )
    handle.close()
    result_path = Path(handle.name)
    try:
        try:
            completed = subprocess.run(
                [str(interpreter), str(worker), str(path), str(result_path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
                env=_pdf_environment(cache),
            )
        except subprocess.TimeoutExpired as exc:
            raise DocumentExtractionError(
                "pdf_subprocess_failed",
                f"pdf subprocess timed out after {int(timeout_s)}s",
            ) from exc
        except OSError as exc:
            raise DocumentExtractionError(
                "pdf_subprocess_failed",
                f"cannot start pdf interpreter: {type(exc).__name__}",
            ) from exc

        if completed.returncode == PDF_EXIT_DOCLING_MISSING:
            raise DocumentExtractionError(
                "docling_not_installed",
                _stderr_tail(completed.stderr) or "Docling is not installed",
                skipped=True,
                versions={
                    "dedoc": None,
                    "docling": None,
                    "python": _python_version(interpreter),
                },
            )
        if completed.returncode != 0:
            tail = _stderr_tail(completed.stderr)
            raise DocumentExtractionError(
                "pdf_subprocess_failed",
                f"pdf worker exited with code {completed.returncode}: {tail}",
            )

        try:
            payload = read_json(result_path)
        except EvalDataError as exc:
            raise DocumentExtractionError(
                "pdf_subprocess_failed",
                "pdf worker produced no valid result JSON",
            ) from exc
    finally:
        try:
            result_path.unlink()
        except OSError:
            pass

    if not isinstance(payload, Mapping):
        raise DocumentExtractionError(
            "pdf_subprocess_failed", "pdf worker result is not an object"
        )
    markdown = payload.get("markdown")
    tree = payload.get("tree")
    if not isinstance(markdown, str) or not markdown.strip():
        raise DocumentExtractionError(
            "pdf_subprocess_failed", "pdf worker returned no Markdown"
        )
    if tree is not None and not isinstance(tree, dict):
        raise DocumentExtractionError(
            "pdf_subprocess_failed", "pdf worker tree is not an object"
        )
    raw_versions = payload.get("versions")
    versions = (
        {str(key): value for key, value in raw_versions.items()}
        if isinstance(raw_versions, Mapping)
        else {}
    )
    return ExtractedDocument(markdown=markdown, tree=tree, versions=versions)


#: Типы ошибок dedoc по префиксу сообщения (research §4.3).
_ERROR_TYPE_MARKERS: Final[tuple[tuple[str, str], ...]] = (
    ("Docling is not installed", "docling_not_installed"),
    ("dedoc is not installed", "dedoc_not_installed"),
    ("LibreOffice", "libreoffice_not_installed"),
    ("libreoffice", "libreoffice_not_installed"),
    ("File is empty", "empty_file"),
    ("does not match the", "container_signature_mismatch"),
    ("Converted document contains no text", "empty_markdown"),
    ("Docling produced no text", "empty_markdown"),
)


def _classify_exception(exc: BaseException) -> tuple[str, bool]:
    """``error_type`` и признак ``skipped`` для исключения парсера."""
    name = type(exc).__name__
    message = str(exc)
    for marker, error_type in _ERROR_TYPE_MARKERS:
        if marker.lower() in message.lower():
            return error_type, error_type in SKIPPED_ERROR_TYPES
    lowered = name.lower()
    if "unsupportedformat" in lowered:
        return "unsupported_format", False
    if "docling" in lowered:
        return "docling_conversion_failure", False
    if "documentparse" in lowered:
        return "document_parse_error", False
    return "extract_error", False


def _tree_bytes(tree: Mapping[str, Any] | None) -> bytes | None:
    """Канонический JSON дерева для ``tree_sha256``; ``None`` без дерева."""
    if tree is None:
        return None
    try:
        return canonical_json(tree)
    except EvalConfigError as exc:
        raise DocumentExtractionError(
            "tree_not_serializable", "parser tree is not JSON serializable"
        ) from exc


def _resolve_corpus_root(
    manifest: Mapping[str, Any], corpus_root: Path | None, repo_root: Path | None
) -> Path:
    """Корень корпуса: явный аргумент или ``corpus_root`` относительно репозитория."""
    if corpus_root is not None:
        return Path(corpus_root)
    declared = Path(str(manifest.get("corpus_root") or "input"))
    if declared.is_absolute():
        return declared
    return Path(repo_root or REPO_ROOT) / declared


def _source_path(root: Path, record: Mapping[str, Any]) -> Path:
    """Путь исходника: только относительный путь манифеста (без ``..``)."""
    relative = record.get("path")
    if not isinstance(relative, str) or not relative.strip():
        raise EvalDataError("manifest document has no path")
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise EvalDataError(f"manifest path must be relative: {relative!r}")
    return root / candidate


def _document_field(record: Mapping[str, Any], name: str) -> str:
    """Обязательное строковое поле записи манифеста."""
    value = record.get(name)
    if not isinstance(value, str) or not value:
        raise EvalDataError(f"manifest document is missing {name!r}")
    return value


def _warm_meta(
    meta_path: Path, markdown_path: Path, tree_path: Path, source_sha256: str
) -> dict[str, Any] | None:
    """Читает ``meta.json`` для warm-skip; ``None`` — нужно парсить заново."""
    if not meta_path.is_file() or not markdown_path.is_file():
        return None
    try:
        meta = read_json(meta_path)
    except EvalDataError:
        return None
    if not isinstance(meta, dict):
        return None
    if meta.get("status") != "ok":
        return None
    if meta.get("source_sha256") != source_sha256:
        return None
    if meta.get("tree_sha256") is not None and not tree_path.is_file():
        return None
    return meta


def _artifact_paths(
    extracted: Path, document_id: str
) -> tuple[Path, Path, Path]:
    """Пути ``.md``, ``.tree.json``, ``.meta.json`` документа."""
    return (
        extracted / f"{document_id}.md",
        extracted / f"{document_id}.tree.json",
        extracted / f"{document_id}.meta.json",
    )


def _write_success(
    extracted: Path,
    document_id: str,
    markdown: str,
    tree: Mapping[str, Any] | None,
    meta: Mapping[str, Any],
) -> None:
    """Пишет артефакты успешного документа; ``meta`` — последним.

    ``meta.json`` — маркер готовности для warm-skip, поэтому он пишется
    после ``.md``/``.tree.json``: неполный комплект не будет пропущен.
    """
    markdown_path, tree_path, meta_path = _artifact_paths(extracted, document_id)
    _write_text_atomic(markdown_path, markdown)
    if tree is not None:
        write_json(tree_path, dict(tree))
    else:
        try:
            tree_path.unlink()
        except OSError:
            pass
    write_json(meta_path, dict(meta))


def _remove_artifacts(extracted: Path, document_id: str) -> None:
    """Удаляет устаревшие ``.md``/``.tree.json`` после неуспешного парса."""
    markdown_path, tree_path, _ = _artifact_paths(extracted, document_id)
    for path in (markdown_path, tree_path):
        try:
            path.unlink()
        except OSError:
            pass


def _collect_failures(
    extracted: Path, manifest_ids: set[str]
) -> list[dict[str, Any]]:
    """Собирает ``failures.jsonl`` из ``meta.json`` всех документов манифеста.

    Источник истины — ``meta.json``: warm-прогон не порождает новых записей,
    а успешный ``--force`` убирает устаревшую ошибку. Строки сортируются по
    пути, поэтому артефакт детерминирован.
    """
    failures: list[dict[str, Any]] = []
    for meta_path in sorted(extracted.glob("*.meta.json")):
        try:
            meta = read_json(meta_path)
        except EvalDataError:
            continue
        if not isinstance(meta, dict):
            continue
        if meta.get("status") not in {"failed", "skipped"}:
            continue
        document_id = meta.get("document_id")
        if document_id not in manifest_ids:
            continue
        failures.append(
            {
                "document_id": document_id,
                "path": meta.get("path"),
                "format": meta.get("format"),
                "status": meta.get("status"),
                "error_type": meta.get("error_type"),
                "message": meta.get("error_message") or "",
            }
        )
    failures.sort(key=lambda row: (str(row["path"]), str(row["document_id"])))
    return failures


def _build_meta(
    record: Mapping[str, Any],
    *,
    status: str,
    error_type: str | None,
    error_message: str | None,
    duration_ms: int,
    markdown_sha256: str | None,
    tree_sha256: str | None,
    parser_versions: Mapping[str, str | None],
    warnings: Sequence[str],
) -> dict[str, Any]:
    """Собирает ``meta.json`` по контракту задачи E2-T2."""
    return {
        "schema_version": EXTRACT_SCHEMA_VERSION,
        "document_id": record["document_id"],
        "path": record["path"],
        "format": record["format"],
        "parser_route": record["parser_route"],
        "source_sha256": record["sha256"],
        "markdown_sha256": markdown_sha256,
        "tree_sha256": tree_sha256,
        # RISK-13: одинаковый Markdown в разных обёртках — одна группа.
        "content_group": markdown_sha256,
        "status": status,
        "error_type": error_type,
        "error_message": error_message,
        "duration_ms": duration_ms,
        "parser_versions": dict(parser_versions),
        "warnings": list(warnings),
    }


def _versions_for(
    route: str,
    parsed_versions: Mapping[str, str | None],
    python_pdf: str | None,
) -> dict[str, str | None]:
    """``parser_versions`` в контрактном виде (dedoc/docling/python обоих).

    ``python_pdf`` — версия PDF-интерпретатора. Для dedoc-маршрута ``python``
    из результата парсера — это eval-процесс, поэтому он не подменяет
    ``python_pdf``; для PDF-маршрута версия приходит от воркера.
    """
    parser_python = (
        parsed_versions.get("python") if route == "docling_subprocess" else None
    )
    return {
        "dedoc": parsed_versions.get("dedoc"),
        "docling": parsed_versions.get("docling"),
        "python_eval": sys.version.split()[0],
        "python_pdf": parser_python or python_pdf,
    }


def extract_corpus(
    manifest: Mapping[str, Any],
    out_dir: Path,
    *,
    force: bool = False,
    only: set[str] | Sequence[str] | None = None,
    corpus_root: Path | None = None,
    repo_root: Path | None = None,
    cache_dir: Path | None = None,
    pdf_python: str | Path | None = None,
    pdf_timeout_s: float = DEFAULT_PDF_TIMEOUT_S,
    dedoc_parser: Callable[[Path, Path], ExtractedDocument] | None = None,
    pdf_parser: Callable[[Path, Path], ExtractedDocument] | None = None,
) -> dict[str, Any]:
    """Извлекает Markdown/дерево для документов манифеста (REQ-2, REQ-16).

    Ошибка одного документа не прерывает прогон: она попадает в
    ``failures.jsonl`` и ``meta.json``, остальные документы обрабатываются.

    Args:
        manifest: словарь ``manifest.json`` (``documents`` обязателен).
        out_dir: каталог артефактов (``extracted/`` и ``failures.jsonl``).
        force: перепарсить даже документы со свежим ``meta.status == "ok"``.
        only: подмножество ``document_id``; пустое/``None`` — все документы.
        corpus_root: корень корпуса; по умолчанию ``manifest["corpus_root"]``
            относительно корня репозитория.
        repo_root: база для относительного ``corpus_root`` (для тестов).
        cache_dir: кэш dedoc/PDF; по умолчанию ``eval/.cache``.
        pdf_python: интерпретатор PDF-воркера (``EVAL_PDF_PYTHON``,
            по умолчанию ``sys.executable``).
        pdf_timeout_s: таймаут одного PDF-воркера.
        dedoc_parser: подмена dedoc-парсера в тестах (``path, cache -> result``).
        pdf_parser: подмена PDF-парсера в тестах (``path, cache -> result``).

    Returns:
        Сводка прогона: счётчики ``ok/failed/skipped/warm_skipped``, разбивка
        ``by_format``, список ``failures``, общая ``duration_ms``.

    Raises:
        EvalDataError: манифест не содержит ``documents`` или путь невалиден.
        EvalConfigError: ``only`` содержит не ``str``.
    """
    if not isinstance(manifest, Mapping):
        raise EvalDataError("manifest must be an object")
    documents = manifest.get("documents")
    if not isinstance(documents, Sequence) or isinstance(documents, (str, bytes)):
        raise EvalDataError("manifest must contain a documents list")
    if not all(isinstance(record, Mapping) for record in documents):
        raise EvalDataError("manifest documents must be objects")

    selected: set[str] | None
    if only is None:
        selected = None
    else:
        if isinstance(only, str):
            raise EvalConfigError("only must be a collection of document ids")
        selected = set()
        for value in only:
            if not isinstance(value, str) or not value:
                raise EvalConfigError("only must contain non-empty strings")
            selected.add(value)

    manifest_ids = {_document_field(record, "document_id") for record in documents}

    root = _resolve_corpus_root(manifest, corpus_root, repo_root)
    target = Path(out_dir)
    extracted = target / "extracted"
    extracted.mkdir(parents=True, exist_ok=True)
    cache = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    cache.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    python_pdf = _python_version(pdf_python_path(pdf_python))

    counters: dict[str, int] = {
        "ok": 0,
        "failed": 0,
        "skipped": 0,
        "warm_skipped": 0,
    }
    by_format: dict[str, dict[str, int]] = {}
    processed = 0

    for record in documents:
        document_id = _document_field(record, "document_id")
        if selected is not None and document_id not in selected:
            continue
        format_name = _document_field(record, "format")
        parser_route = _document_field(record, "parser_route")
        source_sha256 = _document_field(record, "sha256")
        source = _source_path(root, record)
        processed += 1

        format_counts = by_format.setdefault(
            format_name,
            {"ok": 0, "failed": 0, "skipped": 0, "warm_skipped": 0},
        )
        markdown_path, tree_path, meta_path = _artifact_paths(extracted, document_id)

        if not force:
            warm = _warm_meta(meta_path, markdown_path, tree_path, source_sha256)
            if warm is not None:
                counters["warm_skipped"] += 1
                format_counts["warm_skipped"] += 1
                continue

        document_started = time.perf_counter()
        try:
            actual_sha256 = _sha256_file(source)
            if actual_sha256 != source_sha256:
                raise DocumentExtractionError(
                    "sha256_mismatch",
                    "source sha256 differs from manifest (corpus changed)",
                )
            if parser_route == "docling_subprocess":
                parsed = (
                    pdf_parser(source, cache)
                    if pdf_parser is not None
                    else extract_pdf(
                        source,
                        cache,
                        pdf_python=pdf_python,
                        timeout_s=pdf_timeout_s,
                    )
                )
            else:
                parsed = (
                    dedoc_parser(source, cache)
                    if dedoc_parser is not None
                    else extract_dedoc(source, cache)
                )
            markdown = parsed.markdown
            if not isinstance(markdown, str) or not markdown.strip():
                raise DocumentExtractionError(
                    "empty_markdown", "parser returned no Markdown text"
                )
            tree_bytes = _tree_bytes(parsed.tree)
            markdown_sha256 = hashlib.sha256(markdown.encode("utf-8")).hexdigest()
            tree_sha256 = (
                hashlib.sha256(tree_bytes).hexdigest()
                if tree_bytes is not None
                else None
            )
        except DocumentExtractionError as exc:
            error_type = exc.error_type
            error_message = exc.message
            status = "skipped" if exc.skipped else "failed"
            versions = _versions_for(parser_route, exc.versions, python_pdf)
        except Exception as exc:  # REQ-16: ошибка документа не прерывает прогон
            error_type, skipped = _classify_exception(exc)
            error_message = sanitize_message(f"{type(exc).__name__}: {exc}")
            status = "skipped" if skipped else "failed"
            versions = _versions_for(parser_route, {}, python_pdf)
        else:
            duration_ms = int(round((time.perf_counter() - document_started) * 1000))
            meta = _build_meta(
                record,
                status="ok",
                error_type=None,
                error_message=None,
                duration_ms=duration_ms,
                markdown_sha256=markdown_sha256,
                tree_sha256=tree_sha256,
                parser_versions=_versions_for(parser_route, parsed.versions, python_pdf),
                warnings=parsed.warnings,
            )
            _write_success(extracted, document_id, markdown, parsed.tree, meta)
            counters["ok"] += 1
            format_counts["ok"] += 1
            continue

        duration_ms = int(round((time.perf_counter() - document_started) * 1000))
        meta = _build_meta(
            record,
            status=status,
            error_type=error_type,
            error_message=error_message,
            duration_ms=duration_ms,
            markdown_sha256=None,
            tree_sha256=None,
            parser_versions=versions,
            warnings=(),
        )
        _remove_artifacts(extracted, document_id)
        write_json(meta_path, meta)
        counters[status] += 1
        format_counts[status] += 1

    failures = _collect_failures(extracted, manifest_ids)
    write_jsonl(target / FAILURES_FILE, failures)
    return {
        "schema_version": EXTRACT_SCHEMA_VERSION,
        "documents": processed,
        "ok": counters["ok"],
        "failed": counters["failed"],
        "skipped": counters["skipped"],
        "warm_skipped": counters["warm_skipped"],
        "by_format": {name: dict(counts) for name, counts in sorted(by_format.items())},
        "failures": failures,
        "duration_ms": int(round((time.perf_counter() - started) * 1000)),
    }
