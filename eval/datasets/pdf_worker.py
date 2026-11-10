#!/usr/bin/env python3
"""PDF-воркер извлечения Markdown и дерева (B-E6).

Запускается **отдельным процессом** тем же интерпретатором 3.12-venv
(``sys.executable``; в нём установлены Docling 2.143.1 и EasyOCR). Контракт:

* argv: ``<pdf_path> <result_json_path>``;
* результат — JSON-файл ``{markdown, tree, metadata, versions}``;
* stdout не используется, диагностика — только stderr;
* коды выхода: ``0`` — успех, ``3`` — Docling недоступен, ``1`` — ошибка
  парсинга, ``2`` — неверные аргументы.

``HF_HUB_OFFLINE=1``/``TRANSFORMERS_OFFLINE=1`` выставляются до импорта
Docling: сеть не используется, веса берутся из локального HF-кэша.
``TEMP_DIR``/``DEDOC_OUTPUT_DIR`` приходят от родителя (``eval/.cache``);
если их нет — временные каталоги создаются рядом с result JSON.

Скрипт не импортирует ``eval`` и не пишет в ``rag_parser/output/``: подкласс
``DedocParser`` с no-op ``save_results`` (research §3.3).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

EXIT_OK = 0
EXIT_PARSE_FAILED = 1
EXIT_BAD_ARGUMENTS = 2
EXIT_DOCLING_MISSING = 3


def _repo_root() -> Path:
    """Корень репозитория: ``eval/datasets/pdf_worker.py`` → … → корень."""
    return Path(__file__).resolve().parents[2]


def _configure_environment(result_path: Path) -> None:
    """Offline-режим HF и временные каталоги — до импорта ``rag_parser``."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    os.environ.setdefault(
        "TEMP_DIR", str(result_path.parent / ".pdf_worker_temp")
    )
    os.environ.setdefault(
        "DEDOC_OUTPUT_DIR", str(result_path.parent / ".pdf_worker_output")
    )
    root = _repo_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def _package_version(distribution: str) -> str | None:
    """Версия дистрибутива из метаданных пакета; ``None``, если не установлен."""
    try:
        import importlib.metadata

        return importlib.metadata.version(distribution)
    except Exception:  # noqa: BLE001 - версия необязательна
        return None


def _write_result(path: Path, payload: dict[str, Any]) -> None:
    """Атомарная запись результата (``.tmp`` + ``os.replace``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _parse_pdf(source: Path) -> dict[str, Any]:
    """Парсит PDF штатным ``DedocParser`` без записи в прод-каталог."""
    from rag_parser.parsers.dedoc_parser import DedocParser, dedoc_version

    class _NoSaveDedocParser(DedocParser):
        """``parse()`` без записи артефактов: единственная точка записи — ``save_results``."""

        def __init__(self) -> None:
            super().__init__()
            self._artifact_dir = Path(os.environ["DEDOC_OUTPUT_DIR"])

        def save_results(
            self, document_id: str, tree: dict[str, Any], markdown: str
        ) -> dict[str, Path]:
            return {
                "output_dir": self._artifact_dir,
                "raw_tree": self._artifact_dir / f"raw_dedoc_tree_{document_id}.json",
                "markdown": self._artifact_dir / f"parsed_{document_id}.md",
            }

    result = _NoSaveDedocParser().parse(source)
    tree = result.tree.to_dict() if result.tree is not None else None
    return {
        "markdown": result.markdown,
        "tree": tree,
        "metadata": dict(result.metadata),
        "versions": {
            "dedoc": str(dedoc_version()),
            "docling": _package_version("docling"),
            "python": sys.version.split()[0],
        },
    }


def main(argv: list[str]) -> int:
    """Точка входа воркера; возвращает код процесса."""
    if len(argv) != 2:
        print(
            "usage: pdf_worker.py <pdf_path> <result_json_path>",
            file=sys.stderr,
        )
        return EXIT_BAD_ARGUMENTS
    source = Path(argv[0])
    result_path = Path(argv[1])
    _configure_environment(result_path)

    from rag_parser.parsers.docling_converter import is_docling_available

    if not is_docling_available():
        print(
            "Docling is not installed in the pdf interpreter",
            file=sys.stderr,
        )
        return EXIT_DOCLING_MISSING

    try:
        payload = _parse_pdf(source)
    except Exception as exc:  # noqa: BLE001 - ошибка уходит родителю
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_PARSE_FAILED

    _write_result(result_path, payload)
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover - запуск отдельным процессом
    raise SystemExit(main(sys.argv[1:]))
