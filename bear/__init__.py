"""BEAR — прод-срез архитектуры RAG.

Пакет намеренно не импортирует инфраструктуру на верхнем уровне: доменный
слой (``bear.domain``) должен оставаться лёгким и импортироваться без
SQLAlchemy/Qdrant/torch/redis/httpx.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
