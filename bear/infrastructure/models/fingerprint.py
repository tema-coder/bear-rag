"""Отпечатки весов и remote-code без сети (REQ-M2, REQ-M3, REQ-M10).

Идея та же, что в ``eval/weights.py``, но модуль самодостаточен: ``bear`` не
импортирует бенчмарк (TECH-9). ``sha256`` считается потоково, большие веса не
читаются в память целиком.

Канонический формат отпечатка (E.1):

* ``weights_fingerprint`` — ``sha256`` по строкам
  ``relative_path + b"\\x00" + file_sha256 + b"\\n"``, отсортированным по
  ``relative_path``; входят все регулярные файлы каталога модели, кроме
  скрытых и ``*.py`` (remote-code учитывается отдельно);
* ``remote_code_fingerprint`` — тот же формат, но только по ``*.py``.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Final

__all__ = [
    "DEFAULT_HF_CACHE",
    "hf_cache_root",
    "remote_code_fingerprint",
    "sha256_file",
    "snapshot_dir",
    "weights_fingerprint",
]

#: Кэш Hugging Face по умолчанию (без ENV-переопределений).
DEFAULT_HF_CACHE: Final[Path] = Path("~/.cache/huggingface/hub")

_CHUNK_SIZE: Final[int] = 1024 * 1024
_SEPARATOR: Final[bytes] = b"\x00"
_REMOTE_CODE_SUFFIX: Final[str] = ".py"


def _is_hidden(relative: Path) -> bool:
    """Скрытые компоненты пути (``.cache/``, ``.git/``) не входят в отпечаток."""
    return any(part.startswith(".") for part in relative.parts)


def sha256_file(path: str | Path) -> str:
    """Потоковый ``sha256`` файла (1 MiB блоки)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def _collect(root: Path, *, python_only: bool) -> dict[str, str]:
    files: dict[str, str] = {}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if _is_hidden(relative):
            continue
        is_python = path.suffix == _REMOTE_CODE_SUFFIX
        if python_only != is_python:
            continue
        files[relative.as_posix()] = sha256_file(path)
    return files


def _digest(files: dict[str, str]) -> str:
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode("utf-8"))
        digest.update(_SEPARATOR)
        digest.update(files[name].encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def weights_fingerprint(root: str | Path) -> str:
    """``weights_fingerprint`` каталога локальной модели (E.1).

    Сеть не используется. Пустой каталог даёт ``sha256`` пустого списка
    (стабильное значение), но адаптеры считают такую модель недоступной.
    """
    directory = Path(root).expanduser()
    return _digest(_collect(directory, python_only=False))


def remote_code_fingerprint(root: str | Path) -> str:
    """``remote_code_sha256`` по ``*.py`` в каталоге модели (E.1)."""
    directory = Path(root).expanduser()
    return _digest(_collect(directory, python_only=True))


def hf_cache_root(cache_dir: str | Path | None = None) -> Path:
    """Корень hub-кэша: аргумент → ``HUGGINGFACE_HUB_CACHE`` → ``HF_HOME/hub``."""
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    hub_cache = os.environ.get("HUGGINGFACE_HUB_CACHE", "").strip()
    if hub_cache:
        return Path(hub_cache).expanduser()
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    return DEFAULT_HF_CACHE.expanduser()


def _repo_dirname(model_name: str) -> str:
    """``org/name`` → ``models--org--name`` (схема hub-кэша HF)."""
    parts = [part for part in model_name.split("/") if part]
    return "models--" + "--".join(parts)


def snapshot_dir(
    model_name: str,
    revision: str | None,
    *,
    cache_dir: str | Path | None = None,
) -> Path | None:
    """Локальный снапшот HF-модели или ``None``; сеть не используется.

    При заданном ``revision`` ищется ровно ``snapshots/<revision>``. Без
    ревизии берётся самый свежий снапшот (только для диагностики; манифест
    требует ``revision`` для ``source=hf``).
    """
    repo_dir = hf_cache_root(cache_dir) / _repo_dirname(model_name)
    snapshots = repo_dir / "snapshots"
    if revision:
        candidate = snapshots / revision
        return candidate if candidate.is_dir() else None
    if not snapshots.is_dir():
        return None
    entries = [path for path in snapshots.iterdir() if path.is_dir()]
    if not entries:
        return None
    return max(entries, key=lambda path: (path.stat().st_mtime, path.name))
