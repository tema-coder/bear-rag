"""CLI харнесса: ``smoke`` и ``manifest`` (REQ-1, REQ-15).

Модуль лёгкий: тяжёлый smoke-контур и обход корпуса импортируются только в
обработчике команды, поэтому ``python -m eval.cli --help`` не поднимает
провайдеров и не читает ``input/``.
Коды возврата: ``0`` — успех, ``2`` — ошибка прогона/аргументов.

Пример::

    python -m eval.cli manifest --input input --out eval/datasets/local/manifest.json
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


def main(argv: Sequence[str] | None = None) -> int:
    """Точка входа CLI; возвращает код процесса (0/2)."""
    args = _parser().parse_args(argv)
    try:
        if args.command == "smoke":
            return _run_smoke(args.out)
        if args.command == "manifest":
            return _run_manifest(args.input, args.out)
    except Exception as exc:  # граница CLI: любой сбой прогона → код 2
        print(
            f"eval {args.command} failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return EXIT_FAILURE
    return EXIT_FAILURE  # pragma: no cover - argparse гарантирует команду


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
