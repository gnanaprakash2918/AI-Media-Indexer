"""Defer busy disposal tasks without blocking newer work."""

from alembic import op

from indexer.db.tables import disposal_retries

revision = "022"
down_revision = "021"


def upgrade():
    disposal_retries.create(op.get_bind())


def downgrade():
    disposal_retries.drop(op.get_bind())
