from alembic import op

from indexer.db.tables import groups

revision = "014"
down_revision = "013"


def upgrade():
    for table in groups[14]:
        table.create(op.get_bind())


def downgrade():
    for table in reversed(groups[14]):
        table.drop(op.get_bind())
