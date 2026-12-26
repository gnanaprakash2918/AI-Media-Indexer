from alembic import op

from indexer.db.tables import groups

revision = "015"
down_revision = "014"


def upgrade():
    for table in groups[15]:
        table.create(op.get_bind())


def downgrade():
    for table in reversed(groups[15]):
        table.drop(op.get_bind())
