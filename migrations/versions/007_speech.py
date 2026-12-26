from alembic import op

from indexer.db.tables import groups

revision = "007"
down_revision = "006"


def upgrade():
    for table in groups[7]:
        table.create(op.get_bind())


def downgrade():
    for table in reversed(groups[7]):
        table.drop(op.get_bind())
