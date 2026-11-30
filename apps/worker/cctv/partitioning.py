from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

CCTV_PARTITIONED_TABLES: dict[str, tuple[str, str]] = {
    "cctv_rule_events_daily": (
        """
        CREATE TABLE IF NOT EXISTS cctv_rule_events_daily (
            id UUID NOT NULL,
            library_id UUID NOT NULL,
            video_id UUID NOT NULL,
            camera_id VARCHAR(128),
            rule_type VARCHAR(64) NOT NULL,
            track_id VARCHAR(128),
            severity VARCHAR(32) NOT NULL DEFAULT 'info',
            occurred_at TIMESTAMPTZ NOT NULL,
            span INT8RANGE NOT NULL,
            bbox JSONB,
            metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (id, occurred_at)
        ) PARTITION BY RANGE (occurred_at);
        """.strip(),
        "occurred_at",
    ),
    "audit_logs_daily": (
        """
        CREATE TABLE IF NOT EXISTS audit_logs_daily (
            id UUID NOT NULL,
            library_id UUID,
            actor_id VARCHAR(255) NOT NULL,
            action VARCHAR(128) NOT NULL,
            resource_type VARCHAR(64) NOT NULL,
            resource_id VARCHAR(128),
            query_text TEXT,
            client_ip VARCHAR(64),
            metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (id, created_at)
        ) PARTITION BY RANGE (created_at);
        """.strip(),
        "created_at",
    ),
}

_SAFE_IDENT_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_PARTITION_DAY_RE = re.compile(r"_(\d{4}_\d{2}_\d{2})$")


def _validate_ident(name: str) -> str:
    if not _SAFE_IDENT_RE.match(name):
        raise ValueError(f"Unsafe SQL identifier: {name!r}")
    return name


def build_day_partitioned_table_sql(base_table: str) -> str:
    """Return CREATE TABLE ... PARTITION BY RANGE DDL for a known CCTV/audit table."""
    clean = _validate_ident(base_table)
    if clean not in CCTV_PARTITIONED_TABLES:
        raise ValueError(f"Unsupported partitioned table: {clean!r}")
    return CCTV_PARTITIONED_TABLES[clean][0]


def partition_child_name(base_table: str, day: date) -> str:
    clean = _validate_ident(base_table)
    return f"{clean}_{day:%Y_%m_%d}"


def build_day_partition_sql(base_table: str, day: date) -> str:
    """Return Postgres DDL creating a single UTC daily child partition."""
    clean = _validate_ident(base_table)
    child = partition_child_name(clean, day)
    start_dt = datetime(day.year, day.month, day.day, tzinfo=UTC)
    end_dt = start_dt + timedelta(days=1)
    return (
        f"CREATE TABLE IF NOT EXISTS {child} PARTITION OF {clean} "
        f"FOR VALUES FROM ('{start_dt.isoformat()}') TO ('{end_dt.isoformat()}')"
    )


async def ensure_day_partitions(
    session: AsyncSession,
    *,
    start_day: date | None = None,
    days_ahead: int = 7,
    tables: Sequence[str] | None = None,
) -> list[str]:
    """Ensure parent RANGE-partitioned tables and daily child partitions exist in Postgres."""
    base = start_day or datetime.now(UTC).date()
    target_tables = list(tables or CCTV_PARTITIONED_TABLES.keys())
    created_names: list[str] = []

    for tbl in target_tables:
        await session.execute(text(build_day_partitioned_table_sql(tbl)))
        for offset in range(max(1, days_ahead + 1)):
            day = base + timedelta(days=offset)
            child = partition_child_name(tbl, day)
            await session.execute(text(build_day_partition_sql(tbl, day)))
            created_names.append(child)
    return created_names


def find_expired_partition_names(
    existing_partitions: Sequence[str],
    *,
    retention_days: int = 30,
    reference_date: date | None = None,
) -> list[str]:
    """Identify YYYY_MM_DD child partitions strictly older than the retention cutoff."""
    ref = reference_date or datetime.now(UTC).date()
    cutoff = ref - timedelta(days=max(1, retention_days))
    expired: list[str] = []
    for name in existing_partitions:
        clean = _validate_ident(name)
        m = _PARTITION_DAY_RE.search(clean)
        if not m:
            continue
        p_day = datetime.strptime(m.group(1), "%Y_%m_%d").date()
        if p_day < cutoff:
            expired.append(clean)
    return sorted(expired)


async def enforce_retention_policy(
    session: AsyncSession,
    *,
    retention_days: int = 30,
    reference_date: date | None = None,
    tables: Sequence[str] | None = None,
) -> list[str]:
    """Drop expired daily child partitions in Postgres according to retention_days."""
    target_tables = [_validate_ident(t) for t in (tables or CCTV_PARTITIONED_TABLES.keys())]
    existing: list[str] = []
    for tbl in target_tables:
        rows = (
            await session.execute(
                text(
                    "SELECT c.relname FROM pg_inherits i "
                    "JOIN pg_class p ON p.oid = i.inhparent "
                    "JOIN pg_class c ON c.oid = i.inhrelid "
                    "WHERE p.relname = :parent_name"
                ),
                {"parent_name": tbl},
            )
        ).scalars().all()
        existing.extend(str(r) for r in rows)

    to_drop = find_expired_partition_names(
        existing,
        retention_days=retention_days,
        reference_date=reference_date,
    )
    for child in to_drop:
        await session.execute(text(f"DROP TABLE IF EXISTS {child}"))
    return to_drop
