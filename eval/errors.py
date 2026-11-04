"""Иерархия ошибок харнесса ``eval/``.

Все ошибки харнесса наследуются от :class:`EvalError`, чтобы вызывающий код
мог отделить сбой измерительного контура от ошибок прод-кода. Тексты
сообщений **не содержат** секретов (``HF_TOKEN``, ``QDRANT_API_KEY``) и полных
текстов документов: в сообщение попадают только имена файлов, номера строк и
идентификаторы (Security NFR, REQ-17).

``EvalConfigError`` дополнительно наследуется от :class:`ValueError`: ТЗ
требует ``ValueError`` на ``NaN``/``Inf`` в каноническом JSON, поэтому
работают обе формы ловли.
"""

from __future__ import annotations

__all__ = [
    "EvalConfigError",
    "EvalDataError",
    "EvalError",
    "EvalMemoryError",
    "EvalRunError",
]


class EvalError(Exception):
    """Базовая ошибка харнесса оценки."""


class EvalConfigError(EvalError, ValueError):
    """Некорректная конфигурация: параметры, ``config_hash``, ``run_id``.

    Наследует :class:`ValueError`, потому что ТЗ требует ``ValueError`` на
    ``NaN``/``Inf`` в канонической сериализации.
    """


class EvalDataError(EvalError):
    """Данные харнесса: битый JSONL/JSON, отсутствующий или нечитаемый файл."""


class EvalRunError(EvalError):
    """Сбой прогона харнесса (индексация, поиск, отчёт) вне конфига и данных."""


class EvalMemoryError(EvalRunError):
    """Пик RSS достиг guard-порога: прогон остановлен до OOM-killer.

    Сообщение содержит только стадию, ``VmHWM`` и порог — без текстов
    документов/запросов (Security NFR, REQ-17).
    """
