"""Retain pending object cleanup and the result of an accepted upload review."""

from alembic import op

from indexer.db.tables import groups

revision = "020"
down_revision = "019"


def upgrade():
    for table in groups[20]:
        table.create(op.get_bind())


def downgrade():
    for table in reversed(groups[20]):
        table.drop(op.get_bind())
