"""ACL-сервис BEAR (REQ-B12).

``AuthorizationService`` работает только с портами репозиториев и доменом.
``AllowAllAuthorization`` разрешён только профилям stand/dev; composition
root отвергает его в prod.
"""

from __future__ import annotations

from uuid import UUID

from bear.domain.entities import Document, SpaceMembership, User
from bear.domain.enums import Role
from bear.domain.ports import DocumentRepository, SpaceMembershipRepository

__all__ = ["AllowAllAuthorization", "AuthorizationService"]

_READ_ROLES = frozenset({Role.USER, Role.SPACE_ADMIN, Role.SYSTEM_ADMIN})
_ADMIN_ROLES = frozenset({Role.SPACE_ADMIN, Role.SYSTEM_ADMIN})


def _metadata_role(user: User) -> Role | None:
    value = user.metadata.get("role")
    if isinstance(value, Role):
        return value
    try:
        return Role(str(value))
    except (TypeError, ValueError):
        return None


def _is_system_admin(user: User) -> bool:
    return _metadata_role(user) is Role.SYSTEM_ADMIN


class AuthorizationService:
    """Матрица ролей поверх ``SpaceMembershipRepository``."""

    def __init__(
        self,
        memberships: SpaceMembershipRepository,
        documents: DocumentRepository | None = None,
    ) -> None:
        self._memberships = memberships
        self._documents = documents

    async def _membership(self, user: User, space_id: UUID) -> SpaceMembership | None:
        return await self._memberships.get(space_id, user.id)

    async def _role(self, user: User, space_id: UUID) -> Role | None:
        if _is_system_admin(user):
            return Role.SYSTEM_ADMIN
        membership = await self._membership(user, space_id)
        return membership.role if membership is not None else None

    async def _document(self, document_id: UUID) -> Document | None:
        if self._documents is None:
            return None
        return await self._documents.get(document_id)

    async def can_access_space(self, user: User, space_id: UUID) -> bool:
        return await self._role(user, space_id) in _READ_ROLES

    async def can_upload(self, user: User, space_id: UUID) -> bool:
        return await self._role(user, space_id) in _READ_ROLES

    async def can_search(self, user: User, space_id: UUID) -> bool:
        return await self._role(user, space_id) in _READ_ROLES

    async def can_read_document(self, user: User, document_id: UUID) -> bool:
        document = await self._document(document_id)
        if document is None:
            return False
        return await self._role(user, document.space_id) in _READ_ROLES

    async def can_delete_document(self, user: User, document_id: UUID) -> bool:
        document = await self._document(document_id)
        if document is None:
            return False
        role = await self._role(user, document.space_id)
        if role in _ADMIN_ROLES:
            return True
        return role is Role.USER and document.owner_id == user.id

    async def can_admin_space(self, user: User, space_id: UUID) -> bool:
        return await self._role(user, space_id) in _ADMIN_ROLES

    async def can_admin_system(self, user: User) -> bool:
        return _is_system_admin(user)

    # --- имена из REQ-B12 (совместимые алиасы порта can_*) --------------- #
    async def check_space_access(self, user: User, space_id: UUID) -> bool:
        return await self.can_access_space(user, space_id)

    async def check_document_read(self, user: User, document_id: UUID) -> bool:
        return await self.can_read_document(user, document_id)

    async def check_document_upload(self, user: User, space_id: UUID) -> bool:
        return await self.can_upload(user, space_id)

    async def check_document_delete(self, user: User, document_id: UUID) -> bool:
        return await self.can_delete_document(user, document_id)

    async def check_space_admin(self, user: User, space_id: UUID) -> bool:
        return await self.can_admin_space(user, space_id)

    async def check_system_admin(self, user: User) -> bool:
        return await self.can_admin_system(user)


class AllowAllAuthorization:
    """Разрешает всё; допустим только в stand/dev (REQ-B12)."""

    async def can_access_space(self, user: User, space_id: UUID) -> bool:
        return True

    async def can_upload(self, user: User, space_id: UUID) -> bool:
        return True

    async def can_search(self, user: User, space_id: UUID) -> bool:
        return True

    async def can_read_document(self, user: User, document_id: UUID) -> bool:
        return True

    async def can_delete_document(self, user: User, document_id: UUID) -> bool:
        return True

    async def can_admin_space(self, user: User, space_id: UUID) -> bool:
        return True

    async def can_admin_system(self, user: User) -> bool:
        return True
