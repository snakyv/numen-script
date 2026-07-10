"""Persist deterministic execution plans per job run.

Revision ID: 0002_execution_plans
Revises: 0001_durable_jobs
Create Date: 2026-07-10
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0002_execution_plans"
down_revision = "0001_durable_jobs"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("job_runs") as batch_op:
        batch_op.add_column(sa.Column("plan_version", sa.String(length=32), nullable=True))
        batch_op.add_column(sa.Column("planner_version", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("plan_hash", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("input_fingerprint", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("execution_plan_artifact_id", sa.String(length=64), nullable=True))

    op.create_index("ix_job_runs_plan_hash", "job_runs", ["plan_hash"], unique=False)
    op.create_index(
        "ix_job_runs_execution_plan_artifact_id",
        "job_runs",
        ["execution_plan_artifact_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_job_runs_execution_plan_artifact_id", table_name="job_runs")
    op.drop_index("ix_job_runs_plan_hash", table_name="job_runs")
    with op.batch_alter_table("job_runs") as batch_op:
        batch_op.drop_column("execution_plan_artifact_id")
        batch_op.drop_column("input_fingerprint")
        batch_op.drop_column("plan_hash")
        batch_op.drop_column("planner_version")
        batch_op.drop_column("plan_version")
