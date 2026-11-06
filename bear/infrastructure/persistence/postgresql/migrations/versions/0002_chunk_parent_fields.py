"""chunk parent fields (already in 0001, no-op)

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-06

Приложение D.2: ``parent_id``, ``parent_kind``, ``chunk_order``,
``breadcrumb``, ``text_for_embedding``, ``block_type`` уже включены в
``0001_initial``. Миграция оставлена как явная контрольная точка истории.
"""

from __future__ import annotations

from collections.abc import Sequence

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
