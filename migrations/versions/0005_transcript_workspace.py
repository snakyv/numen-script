"""Add persistent transcript documents and immutable revision history.

Revision ID: 0005_transcript_workspace
Revises: 0004_resource_fallback
Create Date: 2026-08-12
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0005_transcript_workspace"
down_revision = "0004_resource_fallback"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "transcript_documents",
        sa.Column("job_id", sa.String(length=64), nullable=False),
        sa.Column("revision", sa.Integer(), nullable=False),
        sa.Column("schema_version", sa.Integer(), nullable=False),
        sa.Column("payload_compressed", sa.LargeBinary(), nullable=False),
        sa.Column("payload_size_bytes", sa.Integer(), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("source_result_sha256", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("payload_size_bytes >= 0", name="ck_transcript_documents_payload_size"),
        sa.CheckConstraint("revision >= 1", name="ck_transcript_documents_revision"),
        sa.ForeignKeyConstraint(["job_id"], ["jobs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("job_id"),
    )
    op.create_index(
        "ix_transcript_documents_updated_at",
        "transcript_documents",
        ["updated_at"],
        unique=False,
    )

    op.create_table(
        "transcript_revisions",
        sa.Column("job_id", sa.String(length=64), nullable=False),
        sa.Column("revision", sa.Integer(), nullable=False),
        sa.Column("schema_version", sa.Integer(), nullable=False),
        sa.Column("payload_compressed", sa.LargeBinary(), nullable=False),
        sa.Column("payload_size_bytes", sa.Integer(), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("parent_revision", sa.Integer(), nullable=True),
        sa.Column("parent_sha256", sa.String(length=64), nullable=True),
        sa.Column("mutation_id", sa.String(length=128), nullable=True),
        sa.Column("reason", sa.String(length=32), nullable=False),
        sa.Column("restored_from_revision", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("payload_size_bytes >= 0", name="ck_transcript_revisions_payload_size"),
        sa.CheckConstraint("revision >= 1", name="ck_transcript_revisions_revision"),
        sa.ForeignKeyConstraint(
            ["job_id"],
            ["transcript_documents.job_id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("job_id", "revision"),
        sa.UniqueConstraint(
            "job_id",
            "mutation_id",
            name="uq_transcript_revisions_job_mutation",
        ),
    )
    op.create_index(
        "ix_transcript_revisions_job_created",
        "transcript_revisions",
        ["job_id", "created_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_transcript_revisions_job_created", table_name="transcript_revisions")
    op.drop_table("transcript_revisions")
    op.drop_index("ix_transcript_documents_updated_at", table_name="transcript_documents")
    op.drop_table("transcript_documents")
