from alembic import op

from indexer.db.tables import groups

revision = "003"
down_revision = "002"


def upgrade():
    for table in groups[3]:
        table.create(op.get_bind())


def downgrade():
    for table in reversed(groups[3]):
        table.drop(op.get_bind())
