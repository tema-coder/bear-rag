"""Воспроизводимая загрузка RuBQ 2.0 с GitHub raw (ручной запуск).

Скрипт **не является частью рантайма** харнесса: сеть вызывается только здесь
и только при явном запуске (REQ-17). В коде оценки сетевых вызовов нет.

Источник: https://github.com/vladislavneon/RuBQ (каталог ``RuBQ_2.0/``),
лицензия CC BY-SA 4.0 (README, раздел License). URL зафиксированы на ветке
``main``, но содержимое пинится **sha256**: если файл на GitHub изменится,
загрузка упадёт с ошибкой контрольной суммы, а не подменит данные молча.

Пример::

    python eval/scripts/download_rubq2.py
    python eval/scripts/download_rubq2.py --out eval/datasets/rubq2/raw --force

Каталог ``eval/datasets/rubq2/`` целиком в ``.gitignore``: тексты не
коммитятся.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Final

SOURCE_REF: Final[str] = "main"
RAW_BASE: Final[str] = (
    "https://raw.githubusercontent.com/vladislavneon/RuBQ/"
    f"{SOURCE_REF}/RuBQ_2.0"
)

#: Имя файла → sha256 (research-08 §2.1, пересчитано локально).
FILES_SHA256: Final[Mapping[str, str]] = {
    "RuBQ_2.0_paragraphs.json": (
        "f91c2fd1d688b1d9f0f89f33c61d678c834e4e52ed9e1324bb76477374c5a6ab"
    ),
    "RuBQ_2.0_dev.json": (
        "6cd20dcfad3404736691c5dcee271d19f579b6c5755a1aad4c4de644bc9dfd05"
    ),
    "RuBQ_2.0_test.json": (
        "63d9e32a1bdefb2de713a9ccf3a0f9f0a4a48f2fdddd35b3908d6846b63dc85b"
    ),
    "README.md": (
        "02b3205457ac4ee8c739fc1ad768f36a121abf5fe3e39384fbc3cd98ab775245"
    ),
    "specification_v2.0.md": (
        "8bbcee87370798f918a51dd945f52921d6a42c0f8f99d71281df812ff8c747ad"
    ),
}

DEFAULT_OUT: Final[Path] = Path("eval/datasets/rubq2/raw")
CHUNK_SIZE: Final[int] = 1024 * 1024


class DownloadError(RuntimeError):
    """Ошибка загрузки/контрольной суммы (сообщение без текстов датасета)."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, target: Path, *, timeout: float) -> None:
    """Скачивает ``url`` во временный файл рядом с ``target``."""
    request = urllib.request.Request(
        url, headers={"User-Agent": "rag-eval-rubq-downloader/1.0"}
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, tmp_name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".part"
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            with os.fdopen(descriptor, "wb") as stream:
                for chunk in iter(lambda: response.read(CHUNK_SIZE), b""):
                    stream.write(chunk)
                stream.flush()
                os.fsync(stream.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def fetch(*, out: Path, force: bool, timeout: float) -> int:
    """Скачивает недостающие файлы и проверяет sha256.

    Returns:
        Число скачанных файлов (уже существующие с верным хешем пропускаются).

    Raises:
        DownloadError: сеть недоступна, файл не скачался или хеш не совпал.
    """
    downloaded = 0
    for name, expected in FILES_SHA256.items():
        target = out / name
        if target.is_file() and not force:
            actual = _sha256_file(target)
            if actual == expected:
                print(f"skip {name}: sha256 ok")
                continue
            raise DownloadError(
                f"{name}: existing file has sha256 {actual[:12]}…, "
                f"expected {expected[:12]}… (use --force to re-download)"
            )
        url = f"{RAW_BASE}/{name}"
        print(f"download {name} ← {url}")
        try:
            _download(url, target, timeout=timeout)
        except OSError as exc:
            raise DownloadError(f"{name}: download failed: {exc}") from exc
        actual = _sha256_file(target)
        if actual != expected:
            raise DownloadError(
                f"{name}: sha256 mismatch after download "
                f"(got {actual[:12]}…, expected {expected[:12]}…)"
            )
        downloaded += 1
        print(f"ok {name}: {target.stat().st_size} bytes, sha256 ok")
    return downloaded


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="download_rubq2",
        description="Скачать RuBQ 2.0 raw-файлы с GitHub и проверить sha256.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"каталог raw-файлов (default: {DEFAULT_OUT})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="перекачать даже существующие файлы",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="таймаут сети на файл, секунд (default: 60)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        downloaded = fetch(out=args.out, force=args.force, timeout=args.timeout)
    except DownloadError as exc:
        print(f"download_rubq2 failed: {exc}", file=sys.stderr)
        return 1
    print(f"download_rubq2 ok: downloaded={downloaded} out={args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover - ручной запуск
    raise SystemExit(main())
