"""Среда исполнения прогона: RSS, версии пакетов, offline-ENV (REQ-14, REQ-23).

Модуль намеренно лёгкий: ни ``torch``, ни ``transformers``, ни
``qdrant_client`` не импортируются — версии читаются из метаданных
дистрибутивов, поэтому отсутствие пакета даёт ``None``, а не падение.
"""

from __future__ import annotations

import importlib.metadata
import os
import platform
from pathlib import Path
from typing import Final

__all__ = [
    "MEMORY_LIMIT_MB",
    "OFFLINE_ENV",
    "OFFLINE_ENV_KEYS",
    "memory_guard",
    "peak_rss_mb",
    "set_offline_env",
    "versions",
]

#: Порог пика RSS для тяжёлых прогонов (E4-T2b): при достижении прогон
#: останавливается сам, не дожидаясь OOM-killer (машина 14 GiB).
MEMORY_LIMIT_MB: Final[float] = 7000.0

#: Переменные, гарантирующие отсутствие сети при работе с HF (REQ-14, REQ-15).
OFFLINE_ENV: Final[dict[str, str]] = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
}

#: Ключи ``versions()`` в порядке отчёта (REQ-14).
OFFLINE_ENV_KEYS: Final[tuple[str, ...]] = tuple(OFFLINE_ENV)

#: Дистрибутивы, версии которых фиксируются в ``run.json``.
_VERSION_DISTRIBUTIONS: Final[tuple[str, ...]] = (
    "qdrant-client",
    "numpy",
    "chonkie",
    "transformers",
    "torch",
)


def peak_rss_mb() -> float:
    """Пик RSS процесса в мебибайтах по ``VmHWM`` из ``/proc/self/status``.

    ``VmHWM`` — high-water mark RSS, то есть максимум за всё время жизни
    процесса (REQ-23), а не текущее потребление. На не-Linux платформах или
    при недоступном ``/proc`` возвращается ``0.0`` вместо исключения: прогон
    не должен падать из-за диагностики.

    Returns:
        Неотрицательное число мебибайт; ``0.0``, если значение недоступно.
    """
    try:
        status = Path("/proc/self/status").read_text(
            encoding="utf-8", errors="strict"
        )
    except (OSError, UnicodeDecodeError):
        return 0.0
    for line in status.splitlines():
        if not line.startswith("VmHWM:"):
            continue
        parts = line.split()
        if len(parts) < 2:
            return 0.0
        try:
            kibibytes = int(parts[1])
        except ValueError:
            return 0.0
        if kibibytes <= 0:
            return 0.0
        return kibibytes / 1024.0
    return 0.0


def memory_guard(
    stage: str, *, limit_mb: float = MEMORY_LIMIT_MB
) -> float:
    """Останавливает прогон при ``VmHWM`` ≥ ``limit_mb`` (E4-T2b).

    ``VmHWM`` — пик RSS за всё время жизни процесса, поэтому guard срабатывает
    и тогда, когда память уже была освобождена: для предотвращения OOM это
    безопаснее, чем мгновенный RSS.

    Args:
        stage: метка фазы (``index/dense``, ``index/upsert``, …) для диагностики.
        limit_mb: порог в мебибайтах (по умолчанию :data:`MEMORY_LIMIT_MB`).

    Returns:
        Фактический пик RSS в мебибайтах (для лога).

    Raises:
        EvalMemoryError: пик достиг порога; сообщение содержит только стадию,
            пик и порог.
    """
    from eval.errors import EvalMemoryError

    peak = peak_rss_mb()
    if peak >= float(limit_mb):
        raise EvalMemoryError(
            f"memory guard tripped at stage {stage!r}: VmHWM={peak:.0f} MB "
            f">= limit {float(limit_mb):.0f} MB; stopping before OOM-killer"
        )
    return peak


def _distribution_version(name: str) -> str | None:
    """Версия дистрибутива из метаданных; ``None``, если пакета нет.

    ``importlib.metadata`` не импортирует сам модуль, поэтому вызов не тянет
    тяжёлый стек (venv может не содержать ``torch`` — это штатный режим
    offline smoke).
    """
    try:
        return importlib.metadata.version(name)
    except (importlib.metadata.PackageNotFoundError, ValueError):
        return None


def versions() -> dict[str, str | None]:
    """Версии Python и пакетов харнесса (REQ-14).

    Отсутствующий пакет — ``None``, а не исключение: offline smoke должен
    работать без весового стека. Импорт ленивый по смыслу — метаданные
    читаются только при вызове функции.

    Returns:
        Новый словарь ``python`` + версии ``qdrant-client``, ``numpy``,
        ``chonkie``, ``transformers``, ``torch``.
    """
    result: dict[str, str | None] = {"python": platform.python_version()}
    for name in _VERSION_DISTRIBUTIONS:
        result[name] = _distribution_version(name)
    return result


def set_offline_env() -> dict[str, str]:
    """Выставляет offline-переменные HF и возвращает их значения.

    Глобальный ``os.environ`` меняется намеренно: это требование REQ-14
    (``HF_HUB_OFFLINE=1``). Возвращается новая копия словаря, чтобы тест мог
    проверить значение, не читая окружение.
    """
    os.environ.update(OFFLINE_ENV)
    return dict(OFFLINE_ENV)
