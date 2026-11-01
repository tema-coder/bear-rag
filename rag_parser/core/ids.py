"""Каноническая форма ``document_id`` (L-01 ``security-I4-T7``).

Один документ в разных слоях исторически представлен двумя формами UUID:

* ``uuid4().hex`` — 32 hex-символа без дефисов (``POST /api/parse``,
  ``DocumentStore``, ``BaseParser``);
* dashed-UUID — ``str(UUID)`` (архитектурные ``Chunk``, payload индекса,
  фильтры ``RetrievalFilters``).

Сравнение «сырых» строк в таком контракте даёт ложное «документ не найден»
(UI-удаление по документу не удаляло точки). Поэтому payload, фильтры и
сравнения сервиса используют :func:`canonical_document_id` — dashed-форму.

Модуль зависит только от stdlib: его импортируют ``core``, ``application``
и ``presentation``-слой без тяжёлых зависимостей (TECH-9, REQ-24).
"""

from __future__ import annotations

from typing import Union
from uuid import UUID

__all__ = ["canonical_document_id"]


def canonical_document_id(value: Union[str, UUID]) -> str:
    """Возвращает каноническую (dashed) форму UUID-подобного id.

    Args:
        value: ``UUID``, 32-hex или dashed-UUID. Регистр hex не важен.

    Returns:
        ``str(UUID(value))`` для UUID-подобного значения; исходную строку —
        если это не UUID (legacy-идентификаторы ``DocumentStore`` не должны
        ломаться). ``UUID`` принимается как объект, чтобы вызывающий слой не
        делал ``str()`` вручную в каждом пути.

    Examples:
        >>> canonical_document_id("6F1C8F0E9F2A4D3B8C1E5A7D0B2C4E6F")
        '6f1c8f0e-9f2a-4d3b-8c1e-5a7d0b2c4e6f'
        >>> canonical_document_id("legacy-document")
        'legacy-document'
    """
    if isinstance(value, UUID):
        return str(value)
    text = value if isinstance(value, str) else str(value)
    try:
        return str(UUID(text))
    except (AttributeError, TypeError, ValueError):
        return text
