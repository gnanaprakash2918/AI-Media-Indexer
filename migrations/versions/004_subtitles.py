from alembic import op

from indexer.db.tables import groups

revision = "004"
down_revision = "003"


def upgrade():
    for table in groups[4]:
        table.create(op.get_bind())

    op.execute(
        "CREATE INDEX observation_terms ON observations USING gin (to_tsvector('simple',text))"
    )
    op.execute(
        "CREATE INDEX observation_range ON observations USING gist(int8range(start_ms,end_ms,'[)'))"
    )


def downgrade():
    for table in reversed(groups[4]):
        table.drop(op.get_bind())
