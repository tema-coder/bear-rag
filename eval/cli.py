"""CLI харнесса: ``python -m eval.cli smoke --out <dir>`` (REQ-15).

Модуль лёгкий: тяжёлый smoke-контур импортируется только в обработчике
команды, поэтому ``python -m eval.cli --help`` не поднимает провайдеров.
Коды возврата: ``0`` — успех, ``2`` — ошибка прогона/аргументов.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

__all__ = ["main"]

EXIT_OK = 0
EXIT_FAILURE = 2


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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Точка входа CLI; возвращает код процесса (0/2)."""
    args = _parser().parse_args(argv)
    if args.command != "smoke":  # pragma: no cover - argparse гарантирует
        return EXIT_FAILURE
    try:
        from eval.harness.smoke import run_smoke

        result = run_smoke(args.out)
    except Exception as exc:  # граница CLI: любой сбой прогона → код 2
        print(
            f"eval smoke failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return EXIT_FAILURE
    print(f"eval smoke ok: {result.run_id} → {result.out_dir}")
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
