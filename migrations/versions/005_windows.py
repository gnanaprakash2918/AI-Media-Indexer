from alembic import op

from indexer.db.tables import groups

revision = "005"
down_revision = "004"


def upgrade():
    for table in groups[5]:
        table.create(op.get_bind())


def downgrade():
    for table in reversed(groups[5]):
        table.drop(op.get_bind())
