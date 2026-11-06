"""space retrieval configs (already in 0001, no-op)

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-06

Приложение D.2: таблица ``space_retrieval_configs`` уже создана в
``0001_initial`` (0001 содержит все таблицы D.1). Миграция — контрольная
точка истории, менять схему не требуется.
"""

from __future__ import annotations

from collections.abc import Sequence

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
