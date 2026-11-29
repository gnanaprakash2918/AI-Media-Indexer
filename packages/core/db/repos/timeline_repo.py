from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast
from uuid import UUID

from sqlalchemy import ColumnElement, Table, func, inspect, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from packages.core.db.models import Base, ms_range


def _table_of(model: type[Base]) -> Table:
    return cast(Table, model.__table__)


def _computed_columns(model: type[Base]) -> set[str]:
    return {col.name for col in _table_of(model).columns if col.computed is not None}


def _primary_key_names(model: type[Base]) -> list[str]:
    return [col.name for col in _table_of(model).primary_key.columns]


async def bulk_upsert[TModel: Base](
    session: AsyncSession,
    model: type[TModel],
    rows: Sequence[Mapping[str, Any]],
    *,
    conflict_target: Sequence[str] | None = None,
    update_columns: Sequence[str] | None = None,
) -> list[TModel]:
    """Bulk upsert rows into a Postgres table via INSERT ... ON CONFLICT DO UPDATE."""
    if not rows:
        return []

    computed = _computed_columns(model)
    cleaned_rows = [{k: v for k, v in row.items() if k not in computed} for row in rows]
    target = list(conflict_target) if conflict_target is not None else _primary_key_names(model)
    target_set = set(target)

    insert_stmt = pg_insert(model).values(cleaned_rows)
    if update_columns is not None:
        cols_to_update = [c for c in update_columns if c not in computed and c not in target_set]
    else:
        all_keys = {k for row in cleaned_rows for k in row}
        cols_to_update = [c for c in all_keys if c not in target_set and c not in computed]

    if cols_to_update:
        mapper_attrs = inspect(model).mapper.attrs
        set_mapping: dict[str, Any] = {}
        for col_name in cols_to_update:
            attr = mapper_attrs.get(col_name)
            db_col = attr.columns[0].name if attr is not None else col_name
            set_mapping[db_col] = getattr(insert_stmt.excluded, db_col)
        stmt = insert_stmt.on_conflict_do_update(
            index_elements=target,
            set_=set_mapping,
        ).returning(model)
    else:
        stmt = insert_stmt.on_conflict_do_nothing(index_elements=target).returning(model)

    result = await session.scalars(stmt.execution_options(populate_existing=True))
    return list(result.all())


async def query_overlapping[TSpanModel: Base](
    session: AsyncSession,
    model: type[TSpanModel],
    video_id: UUID,
    start_ms: int,
    end_ms: int,
    *,
    extra_filters: Sequence[ColumnElement[bool]] = (),
) -> list[TSpanModel]:
    """Query rows whose INT8RANGE span overlaps [start_ms, end_ms) using Postgres &&."""
    query_span = ms_range(start_ms, end_ms)
    span_col = cast(Any, model).span
    video_col = cast(Any, model).video_id
    stmt = (
        select(model)
        .where(
            video_col == video_id,
            span_col.overlaps(query_span),
            *extra_filters,
        )
        .order_by(func.lower(span_col).asc(), func.upper(span_col).asc())
    )
    result = await session.scalars(stmt)
    return list(result.all())


class TimelineRepository:
    """Repository facade for timeline upserts and range-overlap queries."""

    async def bulk_upsert[TModel: Base](
        self,
        session: AsyncSession,
        model: type[TModel],
        rows: Sequence[Mapping[str, Any]],
        *,
        conflict_target: Sequence[str] | None = None,
        update_columns: Sequence[str] | None = None,
    ) -> list[TModel]:
        return await bulk_upsert(
            session,
            model,
            rows,
            conflict_target=conflict_target,
            update_columns=update_columns,
        )

    async def query_overlapping[TSpanModel: Base](
        self,
        session: AsyncSession,
        model: type[TSpanModel],
        video_id: UUID,
        start_ms: int,
        end_ms: int,
        *,
        extra_filters: Sequence[ColumnElement[bool]] = (),
    ) -> list[TSpanModel]:
        return await query_overlapping(
            session,
            model,
            video_id,
            start_ms,
            end_ms,
            extra_filters=extra_filters,
        )


__all__ = ["TimelineRepository", "bulk_upsert", "query_overlapping"]
