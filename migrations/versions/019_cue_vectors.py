from alembic import op

from indexer.db.tables import groups

revision = "019"
down_revision = "018"


def upgrade():
    for table in groups[19]:
        table.create(op.get_bind())


def downgrade():
    for table in reversed(groups[19]):
        table.drop(op.get_bind())
