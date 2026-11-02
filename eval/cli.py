"""CLI харнесса: ``smoke``, ``manifest``, ``extract`` и ``chunk``
(REQ-1, REQ-2, REQ-3, REQ-15).

Модуль лёгкий: тяжёлый smoke-контур, обход корпуса, парсеры и чанкер
импортируются только в обработчике команды, поэтому
``python -m eval.cli --help`` не поднимает провайдеров и не читает ``input/``.
Коды возврата: ``0`` — прогон завершён (даже с ошибками документов, REQ-16),
``2`` — ошибка прогона/аргументов.

Примеры::

    python -m eval.cli manifest --input input --out eval/datasets/local/manifest.json
    python -m eval.cli extract --manifest eval/datasets/local/manifest.json \\
        --out eval/datasets/local [--force] [--only <document_id>]
    python -m eval.cli chunk --manifest eval/datasets/local/manifest.json \\
        --out eval/datasets/local [--force] [--chunkers recursive,token]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

__all__ = ["main"]

EXIT_OK = 0
EXIT_FAILURE = 2


def _default_manifest_path() -> Path:
    """Путь манифеста по умолчанию: ``eval/datasets/local/manifest.json``."""
    from eval.config import EVAL_ROOT

    return EVAL_ROOT / "datasets" / "local" / "manifest.json"


def _default_datasets_dir() -> Path:
    """Каталог артефактов корпуса по умолчанию: ``eval/datasets/local``."""
    from eval.config import EVAL_ROOT

    return EVAL_ROOT / "datasets" / "local"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m eval.cli")
    subparsers = parser.add_subparsers(dest="command", required=True)

    smoke = subparsers.add_parser(
        "smoke", help="offline smoke-прогон на stub-провайдерах"
    )
    smoke.add_argument(
        "--out",
        required=True,
        type=Path,
        help="каталог артефактов (run.json, metrics.csv, per_query.jsonl, report.md)",
    )

    manifest = subparsers.add_parser(
        "manifest",
        help="манифест корпуса: sha256, форматы, degraded-покрытие",
    )
    manifest.add_argument(
        "--input",
        type=Path,
        default=Path("input"),
        help="корень корпуса (default: input)",
    )
    manifest.add_argument(
        "--out",
        type=Path,
        default=None,
        help="куда писать manifest.json (default: eval/datasets/local/manifest.json)",
    )

    extract = subparsers.add_parser(
        "extract",
        help="извлечение Markdown/дерева корпуса (dedoc + PDF subprocess)",
    )
    extract.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="manifest.json (default: eval/datasets/local/manifest.json)",
    )
    extract.add_argument(
        "--out",
        type=Path,
        default=None,
        help="каталог артефактов extracted/ и failures.jsonl (default: eval/datasets/local)",
    )
    extract.add_argument(
        "--force",
        action="store_true",
        help="перепарсить документы, даже если meta.status == ok",
    )
    extract.add_argument(
        "--only",
        action="append",
        default=None,
        metavar="DOCUMENT_ID",
        help="только указанные document_id (можно повторять или через запятую)",
    )
    extract.add_argument(
        "--corpus",
        type=Path,
        default=None,
        help="корень корпуса (default: manifest.corpus_root относительно корня репозитория)",
    )
    extract.add_argument(
        "--pdf-python",
        type=Path,
        default=None,
        help="интерпретатор PDF-воркера (default: EVAL_PDF_PYTHON или rag_parser/.venv/bin/python)",
    )

    chunk = subparsers.add_parser(
        "chunk",
        help="чанкинг корпуса (recursive/token) и отчёт целостности",
    )
    chunk.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="manifest.json (default: eval/datasets/local/manifest.json)",
    )
    chunk.add_argument(
        "--out",
        type=Path,
        default=None,
        help="каталог артефактов chunks/ + integrity (default: eval/datasets/local)",
    )
    chunk.add_argument(
        "--force",
        action="store_true",
        help="пересчитать чанки, даже если sha256 и параметры совпадают",
    )
    chunk.add_argument(
        "--chunkers",
        default="recursive,token",
        metavar="LIST",
        help="конфиги чанкинга через запятую (default: recursive,token)",
    )
    chunk.add_argument(
        "--embedding-max-tokens",
        type=int,
        default=8192,
        help="лимит эмбеддера для overflow_share (default: 8192)",
    )
    return parser


def _run_smoke(out: Path) -> int:
    from eval.harness.smoke import run_smoke

    result = run_smoke(out)
    print(f"eval smoke ok: {result.run_id} → {result.out_dir}")
    return EXIT_OK


def _run_manifest(input_root: Path, out: Path | None) -> int:
    """Строит манифест и пишет его атомарно (``write_json`` → ``os.replace``)."""
    from eval.datasets.manifest import build_manifest
    from eval.io.jsonl import write_json

    target = Path(out) if out is not None else _default_manifest_path()
    manifest = build_manifest(input_root)
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json(target, manifest)
    print(
        "eval manifest ok: "
        f"files={manifest['files_total']} "
        f"formats={manifest['formats_covered']} "
        f"coverage={manifest['coverage']} → {target}"
    )
    return EXIT_OK


def _parse_only(values: list[str] | None) -> set[str] | None:
    """Собирает ``--only`` (повторы и значения через запятую) в множество."""
    if not values:
        return None
    selected: set[str] = set()
    for value in values:
        for part in value.split(","):
            item = part.strip()
            if item:
                selected.add(item)
    return selected or None


def _run_extract(
    manifest_path: Path | None,
    out: Path | None,
    *,
    force: bool,
    only: list[str] | None,
    corpus: Path | None,
    pdf_python: Path | None,
) -> int:
    """Извлекает корпус; код 0 даже при ошибках отдельных документов (REQ-16)."""
    from eval.datasets.extract import extract_corpus
    from eval.io.jsonl import read_json

    manifest_target = (
        Path(manifest_path) if manifest_path is not None else _default_manifest_path()
    )
    target = Path(out) if out is not None else _default_datasets_dir()
    manifest = read_json(manifest_target)
    summary = extract_corpus(
        manifest,
        target,
        force=force,
        only=_parse_only(only),
        corpus_root=corpus,
        pdf_python=pdf_python,
    )
    print(
        "eval extract ok: "
        f"ok={summary['ok']} failed={summary['failed']} "
        f"skipped={summary['skipped']} warm={summary['warm_skipped']} "
        f"duration_ms={summary['duration_ms']} → {target}"
    )
    return EXIT_OK


def _run_chunk(
    manifest_path: Path | None,
    out: Path | None,
    *,
    force: bool,
    chunkers: str,
    embedding_max_tokens: int,
) -> int:
    """Чанкует корпус и собирает отчёт целостности; код 0 при ошибках документов."""
    from eval.datasets.chunk import chunk_corpus
    from eval.datasets.integrity import build_integrity_report
    from eval.io.jsonl import read_json

    manifest_target = (
        Path(manifest_path) if manifest_path is not None else _default_manifest_path()
    )
    target = Path(out) if out is not None else _default_datasets_dir()
    manifest = read_json(manifest_target)
    names = tuple(part.strip() for part in chunkers.split(",") if part.strip())
    summary = chunk_corpus(
        target / "extracted",
        manifest,
        target,
        chunkers=names,
        force=force,
    )
    integrity = build_integrity_report(
        target / "extracted",
        target,
        manifest,
        chunkers=names,
        embedding_max_tokens=embedding_max_tokens,
    )
    totals = ", ".join(
        f"{name}={count}" for name, count in summary["chunks_total"].items()
    )
    print(
        "eval chunk ok: "
        f"ok={summary['ok']} failed={summary['failed']} "
        f"skipped={summary['skipped']} warm={summary['warm_skipped']} "
        f"chunks[{totals}] rows={integrity['rows_total']} "
        f"duration_ms={summary['duration_ms']} → {target}"
    )
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    """Точка входа CLI; возвращает код процесса (0/2)."""
    args = _parser().parse_args(argv)
    try:
        if args.command == "smoke":
            return _run_smoke(args.out)
        if args.command == "manifest":
            return _run_manifest(args.input, args.out)
        if args.command == "extract":
            return _run_extract(
                args.manifest,
                args.out,
                force=args.force,
                only=args.only,
                corpus=args.corpus,
                pdf_python=args.pdf_python,
            )
        if args.command == "chunk":
            return _run_chunk(
                args.manifest,
                args.out,
                force=args.force,
                chunkers=args.chunkers,
                embedding_max_tokens=args.embedding_max_tokens,
            )
    except Exception as exc:  # граница CLI: любой сбой прогона → код 2
        print(
            f"eval {args.command} failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return EXIT_FAILURE
    return EXIT_FAILURE  # pragma: no cover - argparse гарантирует команду


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
