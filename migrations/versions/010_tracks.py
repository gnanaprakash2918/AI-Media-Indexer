from alembic import op

from indexer.db.tables import groups

revision = "010"
down_revision = "009"


def upgrade():
    for table in groups[10]:
        table.create(op.get_bind())


def downgrade():
    for table in reversed(groups[10]):
        table.drop(op.get_bind())
