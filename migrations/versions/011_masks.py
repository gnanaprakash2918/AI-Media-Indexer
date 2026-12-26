from alembic import op

from indexer.db.tables import groups

revision = "011"
down_revision = "010"


def upgrade():
    for table in groups[11]:
        table.create(op.get_bind())


def downgrade():
    for table in reversed(groups[11]):
        table.drop(op.get_bind())
