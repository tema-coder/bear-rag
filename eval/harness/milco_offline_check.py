"""Read-only проверка offline remote-code MILCO-300m (E7-T1b, REQ-6, REQ-19).

MILCO-300m объявляет ``model_type="new"`` и ``auto_map`` на
``Alibaba-NLP/new-impl``; базовая конфигурация — ``Alibaba-NLP/gte-multilingual-base``.
В eval-контуре сеть запрещена, поэтому оба репозитория должны заранее лежать
в HF-кэше. Модуль только читает файлы и считает ``sha256``: ничего не
скачивает, не пишет и не поднимает ``torch``.

Схема пути — стандартный hub-кэш HF:
``<hub>/models--<org>--<name>/snapshots/<revision>/<file>``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Final

from eval.weights import _hub_cache_dir, _repo_dirname  # noqa: PLC2701 - та же схема HF-кэша

__all__ = [
    "EXPECTED_REMOTE_CODE",
    "OFFLINE_REMOTE_CODE_REQUIRED",
    "check_offline_remote_code",
]

#: Размер блока потокового чтения (файлы маленькие, но правило общее).
_CHUNK_SIZE: Final[int] = 1024 * 1024

#: ``(repo, revision, file, sha256)`` — фиксированные ревизии remote-code 300m.
EXPECTED_REMOTE_CODE: Final[tuple[tuple[str, str, str, str], ...]] = (
    (
        "Alibaba-NLP/new-impl",
        "40ced75c3017eb27626c9d4ea981bde21a2662f4",
        "configuration.py",
        "3411088045ffb8a9a0aa9936eae275896b39983a2ee5b08f091b44e6289e4fe4",
    ),
    (
        "Alibaba-NLP/new-impl",
        "40ced75c3017eb27626c9d4ea981bde21a2662f4",
        "modeling.py",
        "374670b416fcc82f081c9cd28b5fd61c2bd91bbe18eb4798fcc48a81f9c250a0",
    ),
    (
        "Alibaba-NLP/gte-multilingual-base",
        "9bbca17d9273fd0d03d5725c7a4b0f6b45142062",
        "config.json",
        "711bdc81365fc25d30533cf05b9fdf588e5ba01f18540fbbb1307d787597a313",
    ),
)

#: Каким алиасам нужен remote-code. У 650m sub-config ``xlm-roberta``.
OFFLINE_REMOTE_CODE_REQUIRED: Final[dict[str, tuple[tuple[str, str, str, str], ...]]] = {
    "300m": EXPECTED_REMOTE_CODE,
}


def _sha256_file(path: Path) -> str:
    """Потоковый ``sha256`` файла."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def check_offline_remote_code(
    alias: str, *, cache_dir: str | Path | None = None
) -> dict[str, Any]:
    """Проверяет наличие и ``sha256`` remote-code в локальном HF-кэше.

    Args:
        alias: канонический алиас MILCO (``300m``/``650m``).
        cache_dir: корень hub-кэша; по умолчанию
            ``HUGGINGFACE_HUB_CACHE`` → ``HF_HOME/hub`` → ``~/.cache/huggingface/hub``.

    Returns:
        ``{"required", "ok", "cache_dir", "files", "problems"}``. ``files`` —
        список ``{repo, revision, file, sha256, present, sha256_ok,
        actual_sha256}``; ``sha256`` — ожидаемый хеш. Сеть не используется.
    """
    required = OFFLINE_REMOTE_CODE_REQUIRED.get(str(alias), ())
    root = _hub_cache_dir(cache_dir)
    files: list[dict[str, Any]] = []
    problems: list[str] = []
    for repo, revision, name, expected in required:
        path = root / _repo_dirname(repo) / "snapshots" / revision / name
        present = path.is_file()
        actual = _sha256_file(path) if present else None
        sha256_ok = bool(present and actual == expected)
        files.append(
            {
                "repo": repo,
                "revision": revision,
                "file": name,
                "sha256": expected,
                "present": present,
                "sha256_ok": sha256_ok,
                "actual_sha256": actual,
            }
        )
        if not present:
            problems.append(f"{repo}@{revision}: {name} отсутствует в {root}")
        elif not sha256_ok:
            problems.append(
                f"{repo}@{revision}: {name} sha256 {actual} != {expected}"
            )
    return {
        "required": bool(required),
        "ok": not problems,
        "cache_dir": str(root),
        "files": files,
        "problems": problems,
    }
