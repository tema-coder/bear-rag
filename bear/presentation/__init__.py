"""Presentation-слой BEAR: FastAPI-приложение прод-среза (REQ-B13).

Слой зависит от application/domain; инфраструктура приходит уже собранной
через ``Services`` (composition root). Эндпоинты описаны в Приложении G ТЗ.
"""

from __future__ import annotations

__all__ = ["create_app"]


def create_app(*args, **kwargs):
    """Ленивая ссылка на фабрику, чтобы не импортировать FastAPI при импорте пакета."""

    from bear.presentation.api import create_app as _create_app

    return _create_app(*args, **kwargs)
