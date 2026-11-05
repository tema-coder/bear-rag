"""Фактические веса моделей из локального HF-кэша (REQ-14, E5-T0b).

Правило проекта: одно имя модели = одни веса. Поэтому артефакты прогона
должны позволять сопоставить числа отчёта с конкретными файлами весов.
Модуль **не ходит в сеть**: читается только локальный кэш Hugging Face
(``HF_HOME``/``HUGGINGFACE_HUB_CACHE``/``~/.cache/huggingface/hub``) и
считается ``sha256`` файлов потоково (веса большие).

Отсутствие кэша — не ошибка: :func:`weights_fingerprint` возвращает ``None``
и предупреждает, чтобы прогон/отчёт не падали на машине без весов (в т.ч.
offline smoke на stub-провайдерах).

Модуль лёгкий: только stdlib (REQ-17/TECH-4).
"""

from __future__ import annotations

import hashlib
import os
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

__all__ = ["DEFAULT_HUB_CACHE", "model_weights", "weights_fingerprint"]

#: Кэш Hugging Face по умолчанию (при отсутствии ENV-переопределений).
DEFAULT_HUB_CACHE: Final[Path] = Path("~/.cache/huggingface/hub")

#: Размер блока потокового чтения файлов весов.
_CHUNK_SIZE: Final[int] = 1024 * 1024

#: Разделитель частей в ``weights_sha256``: формат фиксирован, чтобы хеш был
#: стабилен между прогонами и платформами.
_SEPARATOR: Final[bytes] = b"\x00"


def _hub_cache_dir(cache_dir: str | Path | None) -> Path:
    """Корень hub-кэша с учётом ``cache_dir``/``HUGGINGFACE_HUB_CACHE``/``HF_HOME``."""
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    hub_cache = os.environ.get("HUGGINGFACE_HUB_CACHE", "").strip()
    if hub_cache:
        return Path(hub_cache).expanduser()
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    return DEFAULT_HUB_CACHE.expanduser()


def _repo_dirname(model_name: str) -> str:
    """``org/name`` → ``models--org--name`` (схема hub-кэша HF)."""
    parts = [part for part in model_name.split("/") if part]
    return "models--" + "--".join(parts)


def _sha256_file(path: Path) -> str:
    """Потоковый ``sha256`` файла: в память целиком не читается."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def _weights_digest(files: Mapping[str, str]) -> str:
    """``sha256`` по отсортированному списку ``(basename, file_sha256)``."""
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode("utf-8"))
        digest.update(_SEPARATOR)
        digest.update(files[name].encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _warn(model_name: str, message: str) -> None:
    warnings.warn(
        f"weights_fingerprint({model_name!r}): {message}",
        RuntimeWarning,
        stacklevel=3,
    )


def _latest_snapshot(repo_dir: Path) -> Path | None:
    """Самый свежий снапшот по ``mtime``; tie-break — имя каталога."""
    snapshots_dir = repo_dir / "snapshots"
    if not snapshots_dir.is_dir():
        return None
    snapshots = [path for path in snapshots_dir.iterdir() if path.is_dir()]
    if not snapshots:
        return None
    return max(
        snapshots,
        key=lambda path: (path.stat().st_mtime, path.name),
    )


def _revision_ref(repo_dir: Path) -> str | None:
    """Значение ``refs/main`` (mutable ref → sha), если он есть в кэше."""
    ref_path = repo_dir / "refs" / "main"
    if not ref_path.is_file():
        return None
    try:
        value = ref_path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None
    return value or None


def _local_fingerprint(directory: Path, model_name: str) -> dict[str, Any] | None:
    """Отпечаток локального каталога модели (без HF-схемы ``snapshots``).

    Локальные снапшоты MILCO лежат прямо в каталоге (``pytorch_model.bin`` и
    конфиги), а не в hub-кэше ``models--org--name/snapshots/<sha>``. Хеш
    считается по тем же правилам, что и для hub-снапшота: ``files`` —
    ``basename → sha256``, ``weights_sha256`` — sha256 по отсортированным
    парам. ``revision_ref`` у локального каталога отсутствует.
    """
    root = directory.expanduser()
    if not root.is_dir():
        return None
    files = {
        path.name: _sha256_file(path)
        for path in root.iterdir()
        if path.is_file()
    }
    if not files:
        return None
    return {
        "model": model_name,
        "snapshot": root.name,
        "revision_ref": None,
        "files": files,
        "weights_sha256": _weights_digest(files),
    }


def weights_fingerprint(
    model_name: str, *, cache_dir: str | Path | None = None
) -> dict[str, Any] | None:
    """Фиксирует фактические веса модели из локального HF-кэша.

    Если ``model_name`` — путь к существующему каталогу с файлами модели
    (локальный снапшот MILCO), хешируется он, а не hub-кэш. Сеть не
    используется ни в одном случае.

    Args:
        model_name: имя модели как в ``Settings`` (``org/name``).
        cache_dir: корень hub-кэша (для тестов); по умолчанию
            ``HUGGINGFACE_HUB_CACHE`` → ``HF_HOME/hub`` → ``~/.cache/huggingface/hub``.

    Returns:
        ``{"model", "snapshot", "revision_ref", "files", "weights_sha256"}`` или
        ``None``, если снапшота/файлов нет. Сеть не используется.

    Notes:
        ``files`` — ``basename → sha256``; ``weights_sha256`` — sha256 по
        отсортированному списку пар (формат :data:`_SEPARATOR`). ``snapshot`` —
        имя каталога снапшота (revision SHA), ``revision_ref`` — содержимое
        ``refs/main`` (``None``, если ref не сохранён в кэше).
    """
    name = str(model_name or "").strip()
    if not name:
        _warn(name, "empty model name; weights not recorded")
        return None

    local = Path(name).expanduser()
    if local.is_dir():
        fingerprint = _local_fingerprint(local, name)
        if fingerprint is not None:
            return fingerprint

    repo_dir = _hub_cache_dir(cache_dir) / _repo_dirname(name)
    snapshot = _latest_snapshot(repo_dir)
    if snapshot is None:
        _warn(name, f"no snapshot in HF cache {repo_dir}; weights not recorded")
        return None

    files = {
        path.name: _sha256_file(path)
        for path in snapshot.iterdir()
        if path.is_file()
    }
    if not files:
        _warn(name, f"snapshot {snapshot.name} has no files; weights not recorded")
        return None

    return {
        "model": name,
        "snapshot": snapshot.name,
        "revision_ref": _revision_ref(repo_dir),
        "files": files,
        "weights_sha256": _weights_digest(files),
    }


def model_weights(
    embedding_model: str,
    sparse_model: str,
    *,
    cache_dir: str | Path | None = None,
) -> dict[str, dict[str, Any] | None]:
    """Отпечатки dense+sparse моделей для ``run.json → weights``.

    Пустое имя модели (например, артефакт stub-прогона) даёт ``None`` без
    предупреждения: это не отсутствие кэша, а отсутствие модели.
    """
    result: dict[str, dict[str, Any] | None] = {}
    for role, name in (("embedding", embedding_model), ("sparse", sparse_model)):
        text = str(name or "").strip()
        result[role] = (
            weights_fingerprint(text, cache_dir=cache_dir) if text else None
        )
    return result
