from alembic import op

from indexer.db.tables import groups

revision = "009"
down_revision = "008"


def upgrade():
    for table in groups[9]:
        table.create(op.get_bind())


def downgrade():
    for table in reversed(groups[9]):
        table.drop(op.get_bind())
