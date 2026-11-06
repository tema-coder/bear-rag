"""Dev-аутентификация по заголовку ``X-User-Id`` (REQ-B12).

Presentation-слой передаёт значение заголовка как ``token``. Провайдер
принимает только UUID существующего пользователя; иначе ``None`` (401).
"""

from __future__ import annotations

from uuid import UUID

from bear.domain.entities import User
from bear.domain.ports import UserRepository

__all__ = ["DevAuthenticationProvider"]


class DevAuthenticationProvider:
    """``AuthenticationProvider`` для dev/стенда."""

    def __init__(self, users: UserRepository) -> None:
        self._users = users

    async def authenticate(self, token: str) -> User | None:
        if not isinstance(token, str) or not token.strip():
            return None
        try:
            user_id = UUID(token.strip())
        except (TypeError, ValueError):
            return None
        return await self._users.get(user_id)
