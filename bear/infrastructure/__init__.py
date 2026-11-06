"""Инфраструктурные адаптеры BEAR.

Пакет не импортирует тяжёлые зависимости на верхнем уровне: каждый адаптер
импортирует ``sqlalchemy``/``qdrant_client``/``torch`` лениво.
"""

from __future__ import annotations
