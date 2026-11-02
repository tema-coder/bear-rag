"""Манифест корпуса ``input/``: sha256, форматы и честное покрытие (REQ-1).

Модуль отвечает за один детерминированный артефакт —
``eval/datasets/local/manifest.json``. Он фиксирует:

* ``path`` — путь **относительно корня корпуса**, POSIX-разделители, без
  абсолютных путей (переносимость между машинами, REQ-1);
* ``sha256`` и ``size_bytes`` каждого файла (RISK-13: сравнение содержимого,
  а не имён/расширений);
* ``format`` — расширение без точки в нижнем регистре;
* ``parser_route`` — ``docling_subprocess`` для PDF (B-E6: Docling живёт в
  отдельном интерпретаторе) и ``dedoc`` для остальных форматов;
* ``document_id`` = ``uuid5(DOCUMENT_NAMESPACE, sha256)`` — **детерминированный**
  идентификатор (B-E7). Константа :data:`DOCUMENT_NAMESPACE` заморожена:
  смена namespace ломает имена ``extracted/<id>.md``, ``labels.jsonl`` и
  payload индекса между прогонами;
* ``coverage`` — ``full`` только при 14 целевых форматах и ≥2 файлах на
  формат; во всех остальных случаях — ``degraded`` с машиночитаемыми
  причинами (B-E1, RISK-7). Синтетические файлы не создаются;
* ``input_sha256`` — sha256 канонического JSON манифеста без самого поля
  ``input_sha256``; стабилен между запусками и меняется при подмене байта.

Сеть, веса и Qdrant не используются. ``rag_parser`` импортируется только
ради списка расширений ``Settings.SUPPORTED_EXTENSIONS`` (ленивый импорт);
парсеры (``dedoc``/``docling``) не поднимаются.
"""

from __future__ import annotations

import hashlib
import os
import uuid
from pathlib import Path
from typing import Any, Final

from eval.config import canonical_json
from eval.errors import EvalConfigError, EvalDataError

__all__ = [
    "DOCUMENT_NAMESPACE",
    "IMAGE_EXTENSIONS",
    "MANIFEST_SCHEMA_VERSION",
    "TARGET_FORMATS",
    "build_manifest",
]

#: Версия схемы ``manifest.json``; увеличивается при несовместимых правках.
MANIFEST_SCHEMA_VERSION: Final[int] = 1

#: Целевые 14 форматов ТЗ REQ-1. Полное покрытие требует ≥2 файлов на каждый.
TARGET_FORMATS: Final[tuple[str, ...]] = (
    "docx",
    "doc",
    "odt",
    "rtf",
    "xlsx",
    "xls",
    "csv",
    "tsv",
    "pdf",
    "html",
    "htm",
    "txt",
    "xml",
    "md",
)

#: Изображения входят в ``Settings.SUPPORTED_EXTENSIONS``, но не являются
#: документами корпуса: они упаковываются в PDF и не оцениваются как формат.
IMAGE_EXTENSIONS: Final[frozenset[str]] = frozenset({".png", ".jpg", ".jpeg"})

#: Имя, из которого выводится фиксированный namespace документа. Менять нельзя:
#: ``document_id`` — часть контракта артефактов и эталонов (B-E7).
_DOCUMENT_NAMESPACE_NAME: Final[str] = "rag-eval-benchmark/document-sha256/v1"

#: **Замороженный** namespace ``document_id`` (B-E7). Не изменять.
DOCUMENT_NAMESPACE: Final[uuid.UUID] = uuid.uuid5(
    uuid.NAMESPACE_URL, _DOCUMENT_NAMESPACE_NAME
)

#: Каталоги, не относящиеся к корпусу: эталонные артефакты ``input/etalon/``.
_EXCLUDED_DIR_NAMES: Final[frozenset[str]] = frozenset({"etalon"})

#: Размер блока чтения при расчёте sha256 (файлы до 13 МБ — 1 МБ достаточно).
_READ_BLOCK: Final[int] = 1024 * 1024


def _supported_extensions() -> frozenset[str]:
    """Расширения из ``Settings.SUPPORTED_EXTENSIONS`` в нижнем регистре.

    Импорт ``rag_parser.core.config`` ленивый: модуль манифеста должен
    импортироваться без парсеров (REQ-17, TECH-4).
    """
    from rag_parser.core.config import Settings

    return frozenset(str(extension).lower() for extension in Settings().SUPPORTED_EXTENSIONS)


def _sha256_file(path: Path) -> str:
    """SHA-256 содержимого файла; читает блоками, не держит файл в памяти."""
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(_READ_BLOCK), b""):
                digest.update(block)
    except OSError as exc:
        # Без абсолютного пути в сообщении (Security NFR).
        raise EvalDataError(f"cannot read corpus file {path.name!r}") from exc
    return digest.hexdigest()


def _collect_files(corpus_root: Path, extensions: frozenset[str]) -> list[Path]:
    """Собирает регулярные файлы корпуса, отсортированные по относительному пути.

    Обход не следует символьным ссылкам на каталоги (``followlinks=False``):
    ``input/`` сам является симлинком, но внутренние ссылки не должны
    приводить к циклам. Пропускаются скрытые каталоги/файлы (lock-файлы
    LibreOffice вида ``.~lock.*#``) и каталог ``etalon``.
    """
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(corpus_root, followlinks=False):
        # dirnames создаётся os.walk для этого вызова — фильтрация на месте
        # безопасна и не покидает функцию.
        dirnames[:] = sorted(
            name
            for name in dirnames
            if not name.startswith(".") and name not in _EXCLUDED_DIR_NAMES
        )
        directory = Path(dirpath)
        for name in filenames:
            if name.startswith("."):
                continue
            extension = Path(name).suffix.lower()
            if extension not in extensions or extension in IMAGE_EXTENSIONS:
                continue
            candidate = directory / name
            if not candidate.is_file():
                continue
            found.append(candidate)
    return sorted(found, key=lambda path: path.relative_to(corpus_root).as_posix())


def _document_record(path: Path, corpus_root: Path, namespace: uuid.UUID) -> dict[str, Any]:
    """Одна запись манифеста для файла ``path`` (без ``duplicate_of``)."""
    relative = path.relative_to(corpus_root).as_posix()
    sha256 = _sha256_file(path)
    try:
        size_bytes = path.stat().st_size
    except OSError as exc:
        raise EvalDataError(f"cannot stat corpus file {path.name!r}") from exc
    format_name = Path(relative).suffix.lower().lstrip(".")
    return {
        "path": relative,
        "sha256": sha256,
        "size_bytes": size_bytes,
        "format": format_name,
        "parser_route": "docling_subprocess" if format_name == "pdf" else "dedoc",
        "document_id": str(uuid.uuid5(namespace, sha256)),
    }


def _coverage_fields(documents: list[dict[str, Any]]) -> dict[str, Any]:
    """Считает покрытие корпуса и причины деградации (REQ-1, RISK-7).

    ``full`` — только когда присутствуют все :data:`TARGET_FORMATS` и на
    каждый формат приходится ≥2 файла. Любое отклонение — ``degraded`` с
    записями в ``degraded_reasons``.
    """
    docs_per_format: dict[str, int] = {}
    for document in documents:
        format_name = document["format"]
        docs_per_format[format_name] = docs_per_format.get(format_name, 0) + 1
    docs_per_format = dict(sorted(docs_per_format.items()))

    missing_formats = sorted(
        format_name
        for format_name in TARGET_FORMATS
        if format_name not in docs_per_format
    )
    below_two = sorted(
        format_name for format_name, count in docs_per_format.items() if count < 2
    )

    degraded_reasons: list[str] = []
    if missing_formats:
        degraded_reasons.append(f"missing_formats: {', '.join(missing_formats)}")
    if below_two:
        degraded_reasons.append(f"docs_per_format_lt_2: {', '.join(below_two)}")

    is_full = (
        not missing_formats
        and not below_two
        and len(docs_per_format) == len(TARGET_FORMATS)
    )
    return {
        "files_total": len(documents),
        "formats_covered": len(docs_per_format),
        "docs_per_format": docs_per_format,
        "missing_formats": missing_formats,
        "coverage": "full" if is_full else "degraded",
        "degraded_reasons": degraded_reasons,
    }


def build_manifest(
    corpus_root: Path, *, namespace: uuid.UUID | None = None
) -> dict[str, Any]:
    """Строит манифест корпуса (REQ-1, RISK-7, RISK-13, B-E7).

    Args:
        corpus_root: корень корпуса (может быть симлинком, например ``input/``).
            Обходится только чтением; файлы не копируются и не изменяются.
        namespace: namespace для ``uuid5``; по умолчанию — замороженный
            :data:`DOCUMENT_NAMESPACE`. Переопределение допустимо только для
            тестов/экспериментов и делает ``document_id`` несовместимым с
            артефактами прогона.

    Returns:
        Новый словарь: ``schema_version``, ``corpus_root`` (имя каталога, без
        абсолютного пути), ``documents`` (отсортированы по ``path``),
        поля покрытия, ``input_sha256``. Дубликаты содержимого не
        выбрасываются: каждый файл остаётся в ``documents``, у повторных
        появляется ``duplicate_of`` с путём первого по сортировке.

    Raises:
        EvalDataError: корень не каталог, файл не читается/не стат.
        EvalConfigError: ``namespace`` не :class:`uuid.UUID`.
    """
    root = Path(corpus_root)
    if not root.is_dir():
        raise EvalDataError(f"corpus root is not a directory: {root.name!r}")
    if namespace is None:
        namespace = DOCUMENT_NAMESPACE
    elif not isinstance(namespace, uuid.UUID):
        raise EvalConfigError("namespace must be uuid.UUID")

    candidates = _collect_files(root, _supported_extensions())
    records = [_document_record(path, root, namespace) for path in candidates]

    # Дубликаты по содержимому (RISK-13): первый по сортировке — «оригинал»,
    # остальные сохраняются с ссылкой на него. Новые dict, вход не мутируется.
    first_by_sha256: dict[str, str] = {}
    documents: list[dict[str, Any]] = []
    for record in records:
        first_path = first_by_sha256.setdefault(record["sha256"], record["path"])
        if first_path != record["path"]:
            record = {**record, "duplicate_of": first_path}
        documents.append(record)

    body: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        # Только имя каталога: абсолютный путь сделал бы манифест
        # непереносимым и утёк бы в артефакт (REQ-1).
        "corpus_root": root.name or ".",
        "documents": documents,
        **_coverage_fields(documents),
    }
    input_sha256 = hashlib.sha256(canonical_json(body)).hexdigest()
    return {**body, "input_sha256": input_sha256}
