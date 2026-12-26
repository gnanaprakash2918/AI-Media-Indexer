from alembic import op

from indexer.db.tables import groups

revision = "013"
down_revision = "012"


def upgrade():
    for table in groups[13]:
        table.create(op.get_bind())


def downgrade():
    for table in reversed(groups[13]):
        table.drop(op.get_bind())
