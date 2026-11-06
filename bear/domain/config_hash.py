"""Стабильный ``collection_config_hash`` (Приложение F ТЗ).

Реализация canonical JSON + sha256 живёт в :mod:`bear.domain.retrieval`
(S1-T1); здесь она реэкспортируется как доменный контракт коллекции, чтобы
не дублировать формулу. ``hash16`` — первые 16 hex-символов для имени
коллекции ``rag_stand_<hash16>`` (Приложение C.2).
"""

from __future__ import annotations

from bear.domain.errors import ConfigurationError
from bear.domain.retrieval import config_hash

__all__ = ["config_hash", "hash16"]

_HASH16_LENGTH = 16


def hash16(value: str) -> str:
    """Возвращает первые 16 символов SHA-256 конфигурации.

    ``value`` — полный hash из :func:`config_hash` (64 hex-символа).
    Слишком короткое/пустое значение → ``ConfigurationError``.
    """

    normalized = str(value).strip().lower()
    if len(normalized) < _HASH16_LENGTH:
        raise ConfigurationError(
            "collection config hash must contain at least 16 hex characters"
        )
    return normalized[:_HASH16_LENGTH]
