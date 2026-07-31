"""Add bounded ASR resource-fallback lineage and evidence.

Revision ID: 0004_resource_fallback
Revises: 0003_worker_recovery
Create Date: 2026-07-31
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0004_resource_fallback"
down_revision = "0003_worker_recovery"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # SQLite supports adding these independent columns in place. Do not use a
    # batch table rebuild here: dropping the old job_runs table can activate
    # ON DELETE actions and detach existing events/artifacts from their runs.
    op.add_column("job_runs", sa.Column("fallback_from_run_id", sa.String(length=64), nullable=True))
    op.add_column("job_runs", sa.Column("fallback_reason", sa.String(length=128), nullable=True))
    op.add_column("job_runs", sa.Column("fallback_step", sa.Integer(), nullable=True))
    op.add_column(
        "job_runs",
        sa.Column(
            "runtime_overrides",
            sa.JSON(),
            server_default=sa.text("'{}'"),
            nullable=False,
        ),
    )
    op.add_column(
        "job_runs",
        sa.Column(
            "resource_evidence",
            sa.JSON(),
            server_default=sa.text("'{}'"),
            nullable=False,
        ),
    )

    op.create_index(
        "ix_job_runs_fallback_from_run_id",
        "job_runs",
        ["fallback_from_run_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_job_runs_fallback_from_run_id", table_name="job_runs")
    op.drop_column("job_runs", "resource_evidence")
    op.drop_column("job_runs", "runtime_overrides")
    op.drop_column("job_runs", "fallback_step")
    op.drop_column("job_runs", "fallback_reason")
    op.drop_column("job_runs", "fallback_from_run_id")
