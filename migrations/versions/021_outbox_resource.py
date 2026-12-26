"""Find the newest event for one resource within its tenant and library."""

from alembic import op

revision = "021"
down_revision = "020"


def upgrade():
    op.execute(
        "CREATE INDEX outbox_resource_seq "
        "ON outbox (tenant_id, library_id, (payload ->> 'resource'), seq)"
    )


def downgrade():
    op.drop_index("outbox_resource_seq", table_name="outbox")
