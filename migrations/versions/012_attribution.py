from alembic import op

from indexer.db.tables import groups

revision = "012"
down_revision = "011"


def upgrade():
    for table in groups[12]:
        table.create(op.get_bind())


def downgrade():
    for table in reversed(groups[12]):
        table.drop(op.get_bind())
