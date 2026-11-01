"""Общие ошибки векторного контура (dense / sparse / rerank / Qdrant).

Модуль зависит только от stdlib: его импортируют и ``core``, и
``infrastructure``, и ``application``, поэтому тяжёлых зависимостей
(``torch``, ``transformers``, ``qdrant_client``) здесь быть не должно
(TECH-9, REQ-24).

Иерархия намеренно плоская: все ошибки наследуются от ``RuntimeError``,
чтобы вызывающий код мог ловить как конкретный тип, так и общий
``RuntimeError`` без импорта инфраструктуры.
"""

from __future__ import annotations

from typing import Optional

__all__ = [
    "ConfigurationError",
    "InvalidQueryError",
    "ModelUnavailableError",
    "NoChunksError",
    "VectorStoreUnavailableError",
]


class ConfigurationError(RuntimeError):
    """Некорректная конфигурация: неизвестный провайдер, несовместимые ENV.

    Поднимается **при старте** (создание фабрики/провайдера), а не при
    первом запросе (REQ-9). Автоматический fallback на другую реализацию
    при этом запрещён (REQ-10).
    """


class ModelUnavailableError(RuntimeError):
    """Модель недоступна: нет весов/сети, не установлены зависимости, OOM.

    ``role`` — роль модели в контуре (``"dense"`` / ``"sparse"`` /
    ``"rerank"``), ``model_name`` — чекпоинт из ENV. Оба поля нужны API-слою,
    чтобы вернуть 503 ``model_unavailable`` с именем модели (AC-6), не
    разбирая текст сообщения.
    """

    def __init__(
        self,
        message: str,
        *,
        role: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.role = role
        self.model_name = model_name


class NoChunksError(RuntimeError):
    """Нечего индексировать: у документа нет чанков.

    Поднимается use case-ом ``IndexDocumentService`` **до** любых побочных
    эффектов (ничего не удаляется и не пишется). API-слой (I4) мапит эту
    ошибку в ``400`` с кодом ``no_chunks``; текст сообщения не содержит
    содержимого документа (REQ-19).
    """


class InvalidQueryError(RuntimeError):
    """Некорректный поисковый запрос (пустой, не строка или слишком длинный).

    Поднимается use case-ом поиска **до** любых обращений к провайдерам и
    хранилищу (REQ-12). API-слой (I4) мапит эту ошибку в ``400`` с кодом
    ``invalid_query``; сообщение содержит только длину/причину, но не текст
    запроса (REQ-19).
    """


class VectorStoreUnavailableError(RuntimeError):
    """Векторное хранилище недоступно (Qdrant выключен/не отвечает).

    Заглушка контракта для итерации I3 (REQ-17): API вернёт 503
    ``qdrant_unavailable``, в теле не будет traceback.
    """
