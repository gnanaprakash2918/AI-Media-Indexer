from alembic import op

from indexer.db.tables import groups

revision = "018"
down_revision = "017"


def upgrade():
    for table in groups[18]:
        table.create(op.get_bind())


def downgrade():
    for table in reversed(groups[18]):
        table.drop(op.get_bind())
