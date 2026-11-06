"""Синхронный мост к async-операциям стенда (REQ-S3/S6).

Streamlit выполняет страницы в обычном потоке без event loop. Один общий
фоновый loop на процесс нужен, чтобы ``AsyncQdrantClient`` и прочие
async-клиенты всегда использовались в одном и том же loop (иначе httpx
привязывает соединения к разным loop и рвёт их).

Модуль ничего не делает при импорте и не требует запущенного Qdrant.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Coroutine
from typing import Any, TypeVar

__all__ = ["run_sync"]

_T = TypeVar("_T")

_loop: asyncio.AbstractEventLoop | None = None
_loop_lock = threading.Lock()


def _get_loop() -> asyncio.AbstractEventLoop:
    global _loop
    with _loop_lock:
        if _loop is None or _loop.is_closed():
            loop = asyncio.new_event_loop()
            thread = threading.Thread(
                target=loop.run_forever,
                name="stand-async",
                daemon=True,
            )
            thread.start()
            _loop = loop
        return _loop


def run_sync(coro: Coroutine[Any, Any, _T]) -> _T:
    """Выполняет coroutine в общем фоновом loop и возвращает результат."""

    future = asyncio.run_coroutine_threadsafe(coro, _get_loop())
    return future.result()
