"""Настройки загрузки моделей (валидированная копия, REQ-M7).

Модуль лёгкий: только ``pydantic``. Тяжёлые ``torch``/``transformers``
импортируются адаптерами лениво, поэтому ``import bear.infrastructure.models``
не тянет ML-стек.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["DEFAULT_RERANK_INSTRUCTION", "ModelRuntimeSettings"]

#: Инструкция Qwen3-Reranker по умолчанию (карточка модели).
DEFAULT_RERANK_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)


class ModelRuntimeSettings(BaseModel):
    """Валидированные параметры рантайма моделей.

    Экземпляр неизменяем (``frozen=True``): resolver строит провайдеров на
    копии настроек и не мутирует глобальное состояние процесса.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    device: Literal["auto", "cpu", "cuda"] = "auto"
    dense_batch_size: int = Field(default=8, gt=0, le=256)
    sparse_batch_size: int = Field(default=8, gt=0, le=32)
    sparse_top_terms: int = Field(default=256, gt=0, le=4096)
    rerank_batch_size: int = Field(default=8, gt=0, le=32)
    rerank_instruction: str = DEFAULT_RERANK_INSTRUCTION
    #: REQ-M10 (Could): сверять `weights_fingerprint` при загрузке.
    verify_weights: bool = False
