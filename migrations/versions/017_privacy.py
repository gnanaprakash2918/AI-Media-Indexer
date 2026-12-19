from alembic import op

from indexer.db.tables import groups

revision = "017"
down_revision = "016"


def upgrade():
    for table in groups[17]:
        table.create(op.get_bind())


def downgrade():
    for table in reversed(groups[17]):
        table.drop(op.get_bind())
