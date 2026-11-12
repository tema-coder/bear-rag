"""Настройки загрузки моделей (валидированная копия, REQ-M7).

Модуль лёгкий: только ``pydantic``. Тяжёлые ``torch``/``transformers``
импортируются адаптерами лениво, поэтому ``import bear.infrastructure.models``
не тянет ML-стек.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "DEFAULT_RERANK_INSTRUCTION",
    "ModelRuntimeSettings",
    "release_device_cache",
    "resolve_torch_device",
]

#: Инструкция Qwen3-Reranker по умолчанию (карточка модели).
DEFAULT_RERANK_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)


def _is_available(module: Any) -> bool:
    """Безопасно спрашивает ``is_available()`` у возможно отсутствующего бэкенда."""
    checker = getattr(module, "is_available", None)
    if not callable(checker):
        return False
    try:
        return bool(checker())
    except Exception:  # noqa: BLE001 - выбор устройства не должен падать
        return False


def resolve_torch_device(torch_module: Any, requested: str) -> str:
    """Разрешает устройство по политике CUDA → MPS → CPU.

    Явное значение (``cpu``/``cuda``/``mps``) возвращается как есть без
    проверки доступности. Все ``getattr`` безопасные: у урезанного/фейкового
    ``torch`` может не быть ``backends`` или ``mps``.
    """
    if requested != "auto":
        return requested
    if _is_available(getattr(torch_module, "cuda", None)):
        return "cuda"
    if _is_available(getattr(getattr(torch_module, "backends", None), "mps", None)):
        return "mps"
    return "cpu"


def release_device_cache(torch_module: Any) -> None:
    """Освобождает CUDA- и MPS-кэш; отсутствие бэкенда ошибкой не считается."""
    for name in ("cuda", "mps"):
        empty_cache = getattr(getattr(torch_module, name, None), "empty_cache", None)
        if not callable(empty_cache):
            continue
        try:
            empty_cache()
        except Exception:  # noqa: BLE001, S110 - диагностика не должна падать
            pass


class ModelRuntimeSettings(BaseModel):
    """Валидированные параметры рантайма моделей.

    Экземпляр неизменяем (``frozen=True``): resolver строит провайдеров на
    копии настроек и не мутирует глобальное состояние процесса.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    dense_batch_size: int = Field(default=8, gt=0, le=256)
    sparse_batch_size: int = Field(default=8, gt=0, le=32)
    sparse_top_terms: int = Field(default=256, gt=0, le=4096)
    rerank_batch_size: int = Field(default=8, gt=0, le=32)
    rerank_instruction: str = DEFAULT_RERANK_INSTRUCTION
    #: REQ-M10 (Could): сверять `weights_fingerprint` при загрузке.
    verify_weights: bool = False
