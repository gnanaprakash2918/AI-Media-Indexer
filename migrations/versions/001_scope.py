from alembic import op

from indexer.db.tables import groups

revision = "001"
down_revision = None


def upgrade():
    for table in groups[1]:
        table.create(op.get_bind())


def downgrade():
    for table in reversed(groups[1]):
        table.drop(op.get_bind())
