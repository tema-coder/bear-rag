"""OIDC-аутентификация — заглушка (REQ-B12).

Реальная проверка JWT/ID-token требует выбора провайдера, JWKS и
аудитории; это отдельная задача. Заглушка обязана падать явно, а не
пропускать запрос: ``ConfigurationError`` до появления реализации.
"""

from __future__ import annotations

from bear.domain.entities import User
from bear.domain.errors import ConfigurationError

__all__ = ["OidcAuthenticationProvider"]


class OidcAuthenticationProvider:
    """Явная заглушка OIDC-провайдера."""

    def __init__(self, *, issuer: str | None = None, audience: str | None = None) -> None:
        self._issuer = issuer
        self._audience = audience

    async def authenticate(self, token: str) -> User | None:
        # TODO(S3/S4): реализовать проверку подписи JWT через JWKS,
        # валидацию iss/aud/exp и маппинг sub -> UserRepository.
        raise ConfigurationError(
            "OIDC authentication is not implemented; set BEAR_AUTH_MODE=dev"
        )
