"""Add bounded worker recovery lineage and resume evidence.

Revision ID: 0003_worker_recovery
Revises: 0002_execution_plans
Create Date: 2026-07-30
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0003_worker_recovery"
down_revision = "0002_execution_plans"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("job_runs") as batch_op:
        batch_op.add_column(sa.Column("resume_from_run_id", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("recovery_reason", sa.String(length=128), nullable=True))
        batch_op.add_column(
            sa.Column("reused_chunks", sa.Integer(), server_default="0", nullable=False)
        )
        batch_op.add_column(
            sa.Column("reused_audio_seconds", sa.Float(), server_default="0", nullable=False)
        )
        batch_op.add_column(sa.Column("resumed_from_chunk", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("fresh_start_reason", sa.String(length=128), nullable=True))

    op.create_index(
        "ix_job_runs_resume_from_run_id",
        "job_runs",
        ["resume_from_run_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_job_runs_resume_from_run_id", table_name="job_runs")
    with op.batch_alter_table("job_runs") as batch_op:
        batch_op.drop_column("fresh_start_reason")
        batch_op.drop_column("resumed_from_chunk")
        batch_op.drop_column("reused_audio_seconds")
        batch_op.drop_column("reused_chunks")
        batch_op.drop_column("recovery_reason")
        batch_op.drop_column("resume_from_run_id")
