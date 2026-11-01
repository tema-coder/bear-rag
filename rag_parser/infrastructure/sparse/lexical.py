"""Лексический sparse-энкодер без нейросети (``SPARSE_PROVIDER=lexical``).

Назначение: fallback, когда веса learned-sparse модели недоступны, и быстрые
полностью офлайн-прогоны (research-03 §6.1). Вектор строится из BPE-токенов
``tiktoken`` ``cl100k_base``: веса — сублинейная частота ``1 + log(tf)``,
``indices`` — id токенов (``< 100 277``, влезают в Qdrant ``uint32``),
сортировка по возрастанию, top ``SPARSE_TOP_TERMS``, все веса ``> 0``.

**Ограничение качества (важно).** Это не learned sparse и не SPLADE:

* ``cl100k_base`` — BPE-подтокены, а не слова, поэтому русская морфология
  («стандарт» / «стандарта» / «стандарты») не нормализуется и синонимов нет;
* IDF считается не здесь, а хранилищем: включайте ``QDRANT_SPARSE_IDF=true``
  (REQ-21), иначе редкие и частые термы весят одинаково;
* на MIRACL ``ru`` BM25-подобный лексический поиск даёт NDCG@10 ≈ 0.256
  против ≈ 0.658 у neural-sparse OpenSearch (research-03 §0, §6.4) — в hybrid
  с dense-каналом часть потерь компенсируется, но качество sparse-only
  заведомо ниже. Для оценки recall этот энкодер не использовать.

``tiktoken`` импортируется лениво: модуль импортируется без тяжёлых
зависимостей, а словарь BPE читается один раз на процесс.
"""

from __future__ import annotations

import math
from collections import Counter
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence

from rag_parser.core.config import Settings, settings as default_settings
from rag_parser.core.errors import ModelUnavailableError
from rag_parser.core.ports import ModelInfo, SparseEncoder, SparseVector
from rag_parser.infrastructure.sparse._common import finalize_sparse

__all__ = ["LexicalSparseEncoder", "ENCODING_NAME"]

_SPARSE_ROLE = "sparse"
_PROVIDER = "lexical"
ENCODING_NAME = "cl100k_base"


@lru_cache(maxsize=1)
def _get_encoding() -> Any:
    """BPE-словарь ``cl100k_base``: один объект на процесс (ленивая загрузка).

    Загрузка идёт через :func:`rag_parser.core.tokenization.ensure_encoding`
    (M-02): по умолчанию без сети (вендоренный BPE), холодный кэш без
    ``TIKTOKEN_ALLOW_DOWNLOAD=1`` → доменная ``ModelUnavailableError``.
    Непредвиденные ошибки транспорта/загрузки мапятся в неё же, чтобы
    request-path не отдавал сырое исключение.
    """
    from rag_parser.core.tokenization import ensure_encoding

    try:
        return ensure_encoding(ENCODING_NAME)
    except ModelUnavailableError:
        raise
    except ImportError as exc:  # pragma: no cover - зависит от окружения
        raise ModelUnavailableError(
            "tiktoken is required for SPARSE_PROVIDER=lexical; "
            "install requirements.txt",
            role=_SPARSE_ROLE,
            model_name=f"tiktoken:{ENCODING_NAME}",
        ) from exc
    except (OSError, ValueError, RuntimeError) as exc:
        raise ModelUnavailableError(
            f"tiktoken encoding {ENCODING_NAME} is unavailable "
            "for SPARSE_PROVIDER=lexical",
            role=_SPARSE_ROLE,
            model_name=f"tiktoken:{ENCODING_NAME}",
        ) from exc


class LexicalSparseEncoder(SparseEncoder):
    """Офлайн-энкодер на BPE-токенах; веса ``1 + log(tf)``.

    Асимметричного query-пути нет — ``encode_query == encode`` (порт ``SparseEncoder``).
    """

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self._settings = settings if settings is not None else default_settings

    @property
    def model_name(self) -> str:
        return f"tiktoken:{ENCODING_NAME}"

    def encode(self, text: str) -> SparseVector:
        """Разреженный вектор текста: id BPE-токенов и ``1 + log(tf)``."""
        encoding = _get_encoding()
        max_tokens = int(self._settings.SPARSE_MAX_TOKENS)
        # ``disallowed_special=()``: спец-строки вроде "<|endoftext|>" не падают.
        token_ids = encoding.encode(text, disallowed_special=())[:max_tokens]
        if not token_ids:
            return SparseVector(indices=(), values=())
        counts = Counter(token_ids)
        scores: Dict[int, float] = {
            int(token_id): 1.0 + math.log(count)
            for token_id, count in counts.items()
        }
        return finalize_sparse(scores, int(self._settings.SPARSE_TOP_TERMS))

    def encode_batch(self, texts: Sequence[str]) -> List[SparseVector]:
        """Батчевое кодирование; порядок = порядок входа."""
        return [self.encode(text) for text in texts]

    def info(self) -> ModelInfo:
        return ModelInfo(
            role=_SPARSE_ROLE,
            provider=_PROVIDER,
            model_name=self.model_name,
            revision=None,
            dimension=None,
            device="cpu",
            dtype="float32",
            max_tokens=int(self._settings.SPARSE_MAX_TOKENS),
            loaded=True,
        )
