from __future__ import annotations

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from packages.core.config import Settings
from packages.core.storage import ObjectStore


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_db_factory(request: Request) -> async_sessionmaker[AsyncSession]:
    return request.app.state.session_factory


def get_object_store(request: Request) -> ObjectStore:
    return request.app.state.object_store
