"""Безопасная очистка состояния стенда BEAR (S0-T1, REQ-D1/REQ-D2).

По умолчанию скрипт работает в режиме dry-run: печатает инвентаризацию Qdrant,
каталогов прогонов и весов, ничего не удаляя. Удаление возможно только с
``--apply`` и явным подтверждением (``--yes`` или интерактивный ``y/N``).

Скрипт не читает ``.env``. ``QDRANT_API_KEY`` берётся только из окружения и
никогда не печатается.

Коды возврата:
    0 — успех (включая dry-run и отказ пользователя от подтверждения);
    2 — невалидные аргументы/манифест;
    3 — Qdrant недоступен.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_QDRANT_UNAVAILABLE = 3

DEFAULT_PREFIXES = ("rag_eval_", "rag_stand_")
DEFAULT_KEEP = ("rag_dev",)
DEFAULT_QDRANT_URL = "http://127.0.0.1:6333"
DEFAULT_TIMEOUT = 10.0
DEFAULT_MANIFEST = "configs/models.yaml"
DEFAULT_RUNS_DIR = "stand/runs"

REPO_ROOT = Path(__file__).resolve().parents[2]
HF_CACHE = Path.home() / ".cache" / "huggingface" / "hub"

ClientFactory = Callable[[argparse.Namespace], Any]


class UsageError(Exception):
    """Невалидные аргументы или манифест (код возврата 2)."""


@dataclass(frozen=True)
class CollectionRow:
    """Строка инвентаризации Qdrant."""

    name: str
    points: int
    vectors: str
    sparse: str
    action: str


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m stand.scripts.reset_state",
        description="Инвентаризация и безопасная очистка состояния стенда BEAR (dry-run по умолчанию).",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="только показать, что будет удалено (режим по умолчанию)",
    )
    mode.add_argument(
        "--apply",
        action="store_true",
        help="выполнить удаление (требует --yes или интерактивного подтверждения)",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="не спрашивать подтверждение при --apply",
    )
    parser.add_argument(
        "--prefix",
        action="append",
        metavar="PREFIX",
        help=f"префикс коллекций для удаления; можно повторять (по умолчанию: {', '.join(DEFAULT_PREFIXES)})",
    )
    parser.add_argument(
        "--keep",
        action="append",
        metavar="NAME",
        help=f"имена коллекций, которые нельзя удалять; можно повторять (по умолчанию: {', '.join(DEFAULT_KEEP)})",
    )
    parser.add_argument(
        "--delete-runs",
        action="store_true",
        help="удалить каталоги прогонов стенда (только с --apply)",
    )
    parser.add_argument(
        "--runs-dir",
        default=None,
        metavar="PATH",
        help=f"каталог прогонов (по умолчанию: {DEFAULT_RUNS_DIR})",
    )
    parser.add_argument(
        "--hf-report",
        action="store_true",
        help="только отчёт по локальным весам и HF-кэшу, без обращения к Qdrant",
    )
    parser.add_argument(
        "--hf-cache",
        default=None,
        metavar="PATH",
        help="путь к HF-кэшу (по умолчанию: ~/.cache/huggingface/hub)",
    )
    parser.add_argument(
        "--delete-model",
        default=None,
        metavar="ID",
        help="удалить веса модели из configs/models.yaml (только с --apply, только local_path)",
    )
    parser.add_argument(
        "--models-manifest",
        default=DEFAULT_MANIFEST,
        metavar="PATH",
        help=f"манифест моделей (по умолчанию: {DEFAULT_MANIFEST})",
    )
    parser.add_argument(
        "--qdrant-url",
        default=os.environ.get("QDRANT_URL", DEFAULT_QDRANT_URL),
        metavar="URL",
        help=f"URL Qdrant (по умолчанию: {DEFAULT_QDRANT_URL} или QDRANT_URL)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        metavar="SEC",
        help=f"таймаут Qdrant (по умолчанию: {DEFAULT_TIMEOUT:g} с)",
    )
    parser.add_argument(
        "--repo-root",
        default=None,
        metavar="PATH",
        help="корень репозитория для относительных путей манифеста и milco_* (по умолчанию: корень репо)",
    )
    return parser


def _default_client_factory(args: argparse.Namespace) -> Any:
    from qdrant_client import QdrantClient

    kwargs: dict[str, Any] = {"url": args.qdrant_url, "timeout": args.timeout}
    api_key = os.environ.get("QDRANT_API_KEY")
    if api_key:
        kwargs["api_key"] = api_key
    return QdrantClient(**kwargs)


def _names(value: Any) -> str:
    if not value:
        return "-"
    if isinstance(value, dict):
        return ",".join(str(key) for key in value) or "-"
    return "dense"


def _is_selected(name: str, prefixes: Sequence[str], keep: Sequence[str]) -> bool:
    if name in keep:
        return False
    return any(name.startswith(prefix) for prefix in prefixes)


def collect_inventory(
    client: Any,
    prefixes: Sequence[str],
    keep: Sequence[str],
) -> list[CollectionRow]:
    """Собрать инвентаризацию коллекций, не изменяя Qdrant."""
    rows: list[CollectionRow] = []
    for collection in client.get_collections().collections:
        info = client.get_collection(collection.name)
        params = info.config.params
        rows.append(
            CollectionRow(
                name=collection.name,
                points=int(info.points_count or 0),
                vectors=_names(getattr(params, "vectors", None)),
                sparse=_names(getattr(params, "sparse_vectors", None)),
                action="delete" if _is_selected(collection.name, prefixes, keep) else "keep",
            )
        )
    return sorted(rows, key=lambda row: row.name)


def _format_inventory(rows: Sequence[CollectionRow], mode: str) -> list[str]:
    lines = [f"Qdrant inventory (mode={mode})"]
    lines.append(f"{'NAME':<76} {'POINTS':>8} {'VECTORS':<12} {'SPARSE':<8} ACTION")
    for row in rows:
        lines.append(
            f"{row.name:<76} {row.points:>8} {row.vectors:<12} {row.sparse:<8} {row.action}"
        )
    total_points = sum(row.points for row in rows)
    to_delete = sum(1 for row in rows if row.action == "delete")
    lines.append(
        f"TOTAL collections={len(rows)} points={total_points} to_delete={to_delete}"
    )
    return lines


def _collect_runs(runs_dir: Path) -> list[Path]:
    if not runs_dir.is_dir():
        return []
    return sorted(path for path in runs_dir.iterdir() if path.is_dir())


def _print_weights_report(repo_root: Path, hf_cache: Path, out: TextIO) -> None:
    out.write("Weights inventory (read-only)\n")
    local_dirs = sorted(path for path in repo_root.glob("milco_*") if path.is_dir())
    if not local_dirs:
        out.write(f"LOCAL {repo_root}/milco_*: missing\n")
    out.writelines(f"LOCAL {path}\n" for path in local_dirs)
    out.write(f"HF_CACHE {hf_cache}\n")
    if not hf_cache.is_dir():
        out.write("  (missing)\n")
        return
    model_dirs = sorted(path for path in hf_cache.glob("models--*") if path.is_dir())
    out.writelines(f"  {path.name}\n" for path in model_dirs)
    out.write(f"  total_models={len(model_dirs)}\n")


def _load_manifest(manifest_path: Path) -> list[dict[str, Any]]:
    import yaml

    if not manifest_path.is_file():
        raise UsageError(
            f"model manifest not found: {manifest_path} (created in S1-T2); "
            "collection cleanup works without it"
        )
    try:
        data = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise UsageError(f"cannot read model manifest {manifest_path}: {exc}") from exc
    models = data.get("models") if isinstance(data, dict) else data
    if not isinstance(models, list):
        raise UsageError(f"model manifest {manifest_path}: expected a 'models' list")
    return [item for item in models if isinstance(item, dict)]


def _resolve_model_path(
    model_id: str, manifest_path: Path, repo_root: Path
) -> Path:
    models = _load_manifest(manifest_path)
    descriptor = next((item for item in models if item.get("id") == model_id), None)
    if descriptor is None:
        known = ", ".join(str(item.get("id")) for item in models) or "<empty>"
        raise UsageError(f"unknown model id {model_id!r}; manifest ids: {known}")
    if descriptor.get("source") != "local_path" or not descriptor.get("path"):
        raise UsageError(
            f"model {model_id!r} is not a local_path model; refusing to delete weights"
        )
    raw_path = Path(str(descriptor["path"])).expanduser()
    target = raw_path if raw_path.is_absolute() else repo_root / raw_path
    try:
        resolved = target.resolve()
        root = repo_root.resolve()
    except OSError as exc:
        raise UsageError(f"cannot resolve model path for {model_id!r}: {exc}") from exc
    if resolved == root or not resolved.is_relative_to(root):
        raise UsageError(
            f"model {model_id!r} path escapes repository root: {resolved}"
        )
    if not resolved.exists():
        raise UsageError(f"model {model_id!r} path does not exist: {resolved}")
    return resolved


def _confirm(yes: bool, stdin: TextIO, stdout: TextIO) -> bool:
    if yes:
        return True
    if not stdin.isatty():
        raise UsageError(
            "--apply requires confirmation: pass --yes or run interactively"
        )
    stdout.write("Proceed with deletion? [y/N] ")
    stdout.flush()
    return stdin.readline().strip().lower() in {"y", "yes"}


def _run(argv: Sequence[str] | None, client_factory: ClientFactory | None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:  # argparse already printed help/error
        return exc.code if isinstance(exc.code, int) else EXIT_USAGE

    try:
        if args.delete_model and not args.apply:
            raise UsageError(
                "--delete-model requires --apply (weights are never touched without it)"
            )
        if args.hf_report and (args.apply or args.delete_runs or args.delete_model):
            raise UsageError(
                "--hf-report is read-only; do not combine it with --apply/--delete-runs/--delete-model"
            )

        repo_root = Path(args.repo_root).expanduser() if args.repo_root else REPO_ROOT
        hf_cache = Path(args.hf_cache).expanduser() if args.hf_cache else HF_CACHE
        runs_dir = Path(args.runs_dir) if args.runs_dir else repo_root / DEFAULT_RUNS_DIR
        prefixes = tuple(args.prefix) if args.prefix else DEFAULT_PREFIXES
        if any(not prefix for prefix in prefixes):
            raise UsageError("--prefix must not be empty")
        keep = tuple(dict.fromkeys((*DEFAULT_KEEP, *(args.keep or ()))))

        if args.hf_report:
            _print_weights_report(repo_root, hf_cache, sys.stdout)
            return EXIT_OK

        model_path: Path | None = None
        if args.delete_model:
            # Валидируем манифест до любых удалений в Qdrant.
            model_path = _resolve_model_path(
                args.delete_model, Path(args.models_manifest), repo_root
            )

        factory = client_factory or _default_client_factory
        try:
            client = factory(args)
            rows = collect_inventory(client, prefixes, keep)
        except Exception as exc:  # noqa: BLE001 - CLI boundary maps to exit code 3
            print(
                f"Qdrant unavailable: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return EXIT_QDRANT_UNAVAILABLE

        mode = "apply" if args.apply else "dry-run"
        for line in _format_inventory(rows, mode):
            print(line)
        runs = _collect_runs(runs_dir)
        if not runs_dir.is_dir():
            print(f"RUNS {runs_dir}: missing")
        for path in runs:
            action = "delete" if args.delete_runs else "keep"
            print(f"RUN {path.name} action={action}")
        if model_path is not None:
            print(f"MODEL {args.delete_model} path={model_path} action=delete")

        if not args.apply:
            print("dry-run: nothing deleted")
            return EXIT_OK

        if not _confirm(args.yes, sys.stdin, sys.stdout):
            print("aborted: no changes made")
            return EXIT_OK

        deleted = 0
        try:
            for row in rows:
                if row.action == "delete":
                    client.delete_collection(row.name)
                    deleted += 1
        except Exception as exc:  # noqa: BLE001 - CLI boundary maps to exit code 3
            print(
                f"Qdrant error during delete: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return EXIT_QDRANT_UNAVAILABLE
        print(f"deleted_collections={deleted}")

        if model_path is not None:
            shutil.rmtree(model_path)
            print(f"deleted_model={args.delete_model} path={model_path}")

        if args.delete_runs and runs:
            for path in runs:
                shutil.rmtree(path)
            print(f"deleted_runs={len(runs)}")
        return EXIT_OK
    except UsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE


def main(
    argv: Sequence[str] | None = None,
    *,
    client_factory: ClientFactory | None = None,
) -> int:
    """Точка входа скрипта; ``client_factory`` подменяется в offline-тестах."""
    return _run(argv, client_factory)


if __name__ == "__main__":
    raise SystemExit(main())
