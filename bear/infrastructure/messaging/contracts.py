"""Нейтральные DTO сообщений Redis Streams (REQ-B10).

Модуль не импортирует ``redis``: его используют и in-memory заглушка, и
Redis-адаптер, и worker. Поля сообщения — только идентификаторы и
статусные числа; текст документа и секреты в поток не попадают.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = ["StreamMessage"]


@dataclass(frozen=True, slots=True)
class StreamMessage:
    """Одно сообщение consumer group: id + строковые поля."""

    id: str
    fields: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "fields",
            {str(key): str(value) for key, value in self.fields.items()},
        )
