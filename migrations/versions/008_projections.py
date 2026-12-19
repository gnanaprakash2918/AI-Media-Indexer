from alembic import op

from indexer.db.tables import groups

revision = "008"
down_revision = "007"


def upgrade():
    for table in groups[8]:
        table.create(op.get_bind())


def downgrade():
    for table in reversed(groups[8]):
        table.drop(op.get_bind())
