from alembic import op

from indexer.db.tables import groups

revision = "002"
down_revision = "001"


def upgrade():
    for table in groups[2]:
        table.create(op.get_bind())


def downgrade():
    for table in reversed(groups[2]):
        table.drop(op.get_bind())
