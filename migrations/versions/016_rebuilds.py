from alembic import op

from indexer.db.tables import groups

revision = "016"
down_revision = "015"


def upgrade():
    for table in groups[16]:
        table.create(op.get_bind())


def downgrade():
    for table in reversed(groups[16]):
        table.drop(op.get_bind())
