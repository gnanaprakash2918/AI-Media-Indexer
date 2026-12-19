from alembic import op

from indexer.db.tables import groups

revision = "006"
down_revision = "005"


def upgrade():
    for table in groups[6]:
        table.create(op.get_bind())


def downgrade():
    for table in reversed(groups[6]):
        table.drop(op.get_bind())
