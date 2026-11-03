"""Qdrant-клиент харнесса и маппинг транспортных ошибок (TECH-2, REQ-24).

Клиент харнесса строится отдельно от прод-фабрики: в server-режиме нужны
``url``/``api_key``/``timeout`` из :class:`rag_parser.core.config.Settings` и
``prefer_grpc=False``, а local-режим (``:memory:``/``path=``) разрешён **только**
тестам — явным флагом ``allow_local``. Тексты ошибок не содержат URL и ключа:
сообщение — только операция и класс сбоя (Security NFR, REQ-17).

Модуль импортирует ``qdrant_client``, поэтому его нельзя тянуть из
``eval/__init__.py``: ``eval.store`` — отдельный подпакет для E3+.
"""

from __future__ import annotations

from typing import Any, TypeVar

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from rag_parser.core.errors import ConfigurationError, VectorStoreUnavailableError

__all__ = ["build_eval_client", "is_local_client", "qdrant_call"]

_T = TypeVar("_T")

_UNAVAILABLE = "vector store is unavailable"


def _secret_value(api_key: Any) -> str | None:
    """Достаёт строку из ``SecretStr``/строки, не попадая в repr/логи."""
    if api_key is None:
        return None
    value = (
        api_key.get_secret_value()
        if hasattr(api_key, "get_secret_value")
        else api_key
    )
    text = str(value)
    return text or None


def is_local_client(client: Any) -> bool:
    """``True``, если клиент ведёт в ``QdrantLocal`` (``:memory:``/``path=``).

    ``QdrantClient`` — тонкая обёртка: локальная реализация лежит в
    ``client._client``, поэтому проверять надо её, а не внешний тип. В local
    mode ``get_collection`` возвращает захардкоженные HNSW 16/100 и пустой
    ``payload_schema`` (research-05 §2.3), из-за чего проверки HNSW/payload
    там недействительны и пропускаются в :func:`verify_eval_collection`.
    """
    inner = getattr(client, "_client", client)
    try:
        from qdrant_client.local.qdrant_local import QdrantLocal
    except ImportError:  # pragma: no cover - qdrant_client всегда установлен
        return False
    return isinstance(inner, QdrantLocal)


def build_eval_client(settings: Any, *, allow_local: bool = False) -> QdrantClient:
    """Создаёт клиент Qdrant по ``QDRANT_MODE`` из ``Settings``.

    Args:
        settings: объект с ``QDRANT_MODE``, ``QDRANT_URL``, ``QDRANT_API_KEY``
            (``SecretStr`` или строка), ``QDRANT_TIMEOUT_S``,
            ``QDRANT_LOCAL_PATH``.
        allow_local: разрешить ``QDRANT_MODE=local``. По умолчанию ``False``:
            local — только для тестов, иначе REQ-6/TECH-7 нельзя доказать.

    Raises:
        ConfigurationError: неизвестный режим либо local без явного флага.
        VectorStoreUnavailableError: сервер не отвечает; сообщение без URL/ключа.
    """
    mode = str(getattr(settings, "QDRANT_MODE", "server"))
    if mode == "local":
        if not allow_local:
            raise ConfigurationError(
                "QDRANT_MODE=local is allowed only for tests; "
                "pass allow_local=True explicitly"
            )
        path = str(getattr(settings, "QDRANT_LOCAL_PATH", "") or ":memory:")
        return QdrantClient(path=path)
    if mode != "server":
        raise ConfigurationError(
            f"unknown QDRANT_MODE {mode!r}; expected one of: local, server"
        )

    failure: Exception | None = None
    client: QdrantClient | None = None
    try:
        client = QdrantClient(
            url=str(getattr(settings, "QDRANT_URL", "http://localhost:6333")),
            api_key=_secret_value(getattr(settings, "QDRANT_API_KEY", None)),
            timeout=getattr(settings, "QDRANT_TIMEOUT_S", 10.0),
            prefer_grpc=False,
        )
        # Конструктор ленивый: реальная проверка доступности — только запрос.
        client.info()
    except (ResponseHandlingException, UnexpectedResponse, ValueError):
        failure = VectorStoreUnavailableError(
            f"{_UNAVAILABLE}: cannot connect to Qdrant"
        )
    if failure is not None:
        # raise вне except: исходное исключение не попадает в __context__,
        # поэтому URL/ключ не утекают даже через traceback.
        raise failure from None
    if client is None:  # pragma: no cover - защита инварианта вместо assert
        raise VectorStoreUnavailableError(
            f"{_UNAVAILABLE}: cannot connect to Qdrant"
        ) from None
    return client


def qdrant_call(
    operation: str,
    call: Any,
    *,
    local: bool = False,
) -> _T:
    """Выполняет вызов клиента, мапя сбои в ошибки контура (research-05 §2.7).

    404 на чтение существующей коллекции — недоступность, 400/403 —
    конфигурационная ошибка; local-mode ``ValueError`` (нет коллекции)
    превращается в недоступность, чтобы наружу не шёл traceback. Сообщения
    содержат только имя операции.
    """
    failure: Exception | None = None
    try:
        return call()
    except UnexpectedResponse as exc:
        status = getattr(exc, "status_code", None)
        if status == 404:
            failure = VectorStoreUnavailableError(
                f"collection is not created: {operation}"
            )
        elif status in (400, 403):
            failure = ConfigurationError(
                f"qdrant rejected request: {operation} (status {status})"
            )
        else:
            failure = VectorStoreUnavailableError(
                f"{_UNAVAILABLE}: {operation} failed"
            )
    except ResponseHandlingException:
        failure = VectorStoreUnavailableError(
            f"{_UNAVAILABLE}: {operation} failed"
        )
    except ValueError:
        if not local:
            raise
        failure = VectorStoreUnavailableError(
            f"{_UNAVAILABLE}: {operation} failed"
        )
    if failure is None:  # pragma: no cover - защита инварианта вместо assert
        raise VectorStoreUnavailableError(
            f"{_UNAVAILABLE}: {operation} failed"
        ) from None
    raise failure from None
