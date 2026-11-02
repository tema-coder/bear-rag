"""Харнесс оценки RAG-пайплайна (бенчмарк, ADR-006).

Пакет ``eval/`` живёт в корне репозитория отдельно от прод-кода
``rag_parser/`` (TECH-5, REQ-18) и импортируется **без** тяжёлого ML-стека:

* ``torch``, ``transformers``, ``qdrant_client``, ``numpy`` на импорте пакета
  не загружаются (TECH-4, REQ-17);
* внешние API и LLM-SDK в харнессе не используются (REQ-17);
* сеть на импорте не требуется: BPE-кодировка берётся из вендоренного файла
  ``rag_parser`` (REQ-14, ``HF_HUB_OFFLINE=1``).

Подмодули импортируются явно::

    import eval.config          # конфиг, config_hash, run_id
    import eval.io.jsonl        # атомарный JSONL/JSON I/O
    import eval.text.normalize  # нормализация текста
    import eval.text.tokens     # BPE-токенизация (ленивая загрузка tiktoken)
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
