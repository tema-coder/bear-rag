"""Текстовые примитивы харнесса: нормализация и BPE-токенизация.

``normalize``/``contains_normalized`` реэкспортируются для удобства.
Модуль :mod:`eval.text.tokens` намеренно **не** импортируется здесь: он
поднимает ``tiktoken`` (вендоренный BPE) при первом вызове, и импорт пакета
не должен тянуть это зря.
"""

from __future__ import annotations

from eval.text.normalize import contains_normalized, normalize

__all__ = ["contains_normalized", "normalize"]
