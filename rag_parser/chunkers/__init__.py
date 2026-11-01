"""Чанкеры: гибридный (дерево + текст) и текстовые стратегии.

Импорт подпакета не должен тянуть тяжёлые зависимости (TECH-9, REQ-24):
``recursive``/``token``/``sentence`` импортируют ``chonkie`` → ``numpy``,
поэтому публичные имена подгружаются лениво (PEP 562) при первом обращении.
Так ``import rag_parser.frontend.app`` не поднимает ``numpy``/``torch``/
``transformers``/``qdrant_client`` (D-04).
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - только для аннотаций/IDE
    from rag_parser.chunkers.hybrid import HybridRagChunker
    from rag_parser.chunkers.recursive import RecursiveChunker
    from rag_parser.chunkers.semantic import SemanticChunkerRAG
    from rag_parser.chunkers.sentence import SentenceChunkerRAG
    from rag_parser.chunkers.table import TableChunkerRAG
    from rag_parser.chunkers.token import TokenChunkerRAG

__all__ = [
    "TokenChunkerRAG",
    "SentenceChunkerRAG",
    "SemanticChunkerRAG",
    "RecursiveChunker",
    "TableChunkerRAG",
    "HybridRagChunker",
]

#: Публичное имя → модуль, из которого оно берётся.
_LAZY_ATTRS: dict[str, str] = {
    "TokenChunkerRAG": "rag_parser.chunkers.token",
    "SentenceChunkerRAG": "rag_parser.chunkers.sentence",
    "SemanticChunkerRAG": "rag_parser.chunkers.semantic",
    "RecursiveChunker": "rag_parser.chunkers.recursive",
    "TableChunkerRAG": "rag_parser.chunkers.table",
    "HybridRagChunker": "rag_parser.chunkers.hybrid",
}


def __getattr__(name: str) -> Any:
    """Ленивая загрузка публичных чанкеров (PEP 562).

    Raises:
        AttributeError: имя не входит в :data:`__all__`.
    """
    module_name = _LAZY_ATTRS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    # Кэшируем в модуле: повторное обращение не идёт через __getattr__.
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Дополняет ``dir()`` ленивыми именами (для IDE/интроспекции)."""
    return sorted({*globals(), *_LAZY_ATTRS})
