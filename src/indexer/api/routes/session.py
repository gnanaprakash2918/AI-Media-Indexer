from datetime import UTC, datetime, timedelta
from secrets import token_urlsafe
from typing import Literal
from uuid import UUID

from fastapi import Depends, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
from sqlalchemy import select

from indexer.api.deps import (
    LOCAL_OWNER,
    actions,
    current,
    library,
    membership_rows,
    require,
    router,
    transaction,
)
from indexer.db import tables as t
from indexer.db.session import settings
from indexer.providers.capabilities import local_channels

from .links import link_import_enabled
from .models import management_enabled

# Commit session creation and rotation before sending the cookie or redirect.
# The next request may arrive on another connection immediately.
issue_transaction = Depends(transaction, scope="function")


@router.get("/auth/config")
def auth_config() -> dict[str, Literal["local", "fixture", "oidc"]]:
    return {"mode": settings.auth_mode}


class Actor(BaseModel):
    alias: Literal["viewer", "reviewer", "operator", "administrator"]


class Library(BaseModel):
    id: UUID
    title: str
    role: str
    actions: list[str]
    epoch: str
    generation: UUID | None


class Session(BaseModel):
    principal_id: UUID
    csrf: str
    memberships: list[Library]
    expires_at: datetime
    profile: str


async def describe(db, session):
    rows = await membership_rows(db, session.principal_id)
    return Session(
        principal_id=session.principal_id,
        csrf=session.csrf,
        expires_at=session.expires_at,
        profile=settings.profile,
        memberships=[
            Library(
                id=r.id,
                title=r.title,
                role=r.role,
                actions=actions[r.role],
                epoch=str(r.epoch),
                generation=r.active_generation_id,
            )
            for r in rows
        ],
    )


async def issue(db, request, response, subject):
    principal = await db.scalar(
        select(t.principals.c.id).where(t.principals.c.subject_ref == subject)
    )
    if not principal:
        raise HTTPException(401)
    if old := request.cookies.get("indexer"):
        try:
            await db.execute(t.sessions.delete().where(t.sessions.c.id == UUID(old)))
        except ValueError:
            pass
    row = (
        (
            await db.execute(
                t.sessions.insert()
                .values(
                    principal_id=principal,
                    csrf=token_urlsafe(32),
                    expires_at=datetime.now(UTC) + timedelta(hours=2),
                )
                .returning(t.sessions)
            )
        )
        .mappings()
        .one()
    )
    response.set_cookie(
        "indexer",
        str(row.id),
        httponly=True,
        samesite="lax",
        secure=settings.auth_mode == "oidc",
        max_age=7200,
    )
    return await describe(db, row)


@router.post("/local/session")
async def open_local(request: Request, response: Response, db=issue_transaction) -> Session:
    if (
        settings.profile != "fixture"
        or settings.auth_mode != "local"
        or not request.client
        or request.client.host not in ("127.0.0.1", "::1")
        or request.headers.get("X-Indexer") != "1"
    ):
        raise HTTPException(404)
    if await request.body():
        raise HTTPException(422, "This workspace has one local owner")
    return await issue(db, request, response, LOCAL_OWNER)


@router.post("/fixture/session", include_in_schema=False)
async def login(
    actor: Actor, request: Request, response: Response, db=issue_transaction
) -> Session:
    if (
        settings.profile != "fixture"
        or settings.auth_mode != "fixture"
        or not request.client
        or request.client.host not in ("127.0.0.1", "::1")
        or request.headers.get("X-Indexer") != "1"
    ):
        raise HTTPException(404)
    return await issue(db, request, response, "fixture:" + actor.alias)


@router.get("/session")
async def session_info(db=Depends(transaction), session=Depends(current)) -> Session:
    return await describe(db, session)


@router.post("/session/logout", status_code=204)
async def logout(response: Response, db=Depends(transaction), session=Depends(current)):
    await db.execute(t.sessions.delete().where(t.sessions.c.id == session.id))
    response.delete_cookie("indexer")


@router.get("/libraries")
async def libraries(db=Depends(transaction), session=Depends(current)):
    return {"items": (await describe(db, session)).memberships, "next_cursor": None}


@library.get("/capabilities")
async def capabilities(user=Depends(require("read"))):
    channels = ["subtitle", *local_channels()]
    return {
        "actions": actions[user["role"]],
        "epoch": str(user["epoch"]),
        "profiles": ["fixture"] if settings.profile == "fixture" else [],
        "channels": channels,
        "local_retrieval": "frame" in channels,
        "speech": "speech" in channels,
        "local_import": settings.auth_mode == "local" and settings.profile == "fixture",
        "manage_models": management_enabled() and "review" in actions[user["role"]],
        "link_import": link_import_enabled() and "import" in actions[user["role"]],
        "languages": [],
    }


def configure_oidc(app):
    import os
    from urllib.parse import urlsplit

    from authlib.common.errors import AuthlibBaseError
    from authlib.integrations.starlette_client import OAuth
    from joserfc.errors import JoseError
    from starlette.middleware.sessions import SessionMiddleware

    issuer = os.environ["OIDC_ISSUER"]
    callback_url = os.environ["OIDC_CALLBACK"]
    metadata = os.environ["OIDC_METADATA"]
    for value in (issuer, metadata, callback_url):
        url = urlsplit(value)
        if (
            url.scheme != "https"
            or not url.hostname
            or url.username
            or url.fragment
            or "|" in value
        ):
            raise ValueError("Invalid OIDC endpoint")
    app.state.oidc_issuer = issuer
    app.add_middleware(
        SessionMiddleware, secret_key=os.environ["SESSION_SECRET"], https_only=True, max_age=300
    )
    client = OAuth().register(
        "identity",
        server_metadata_url=metadata,
        client_id=os.environ["OIDC_CLIENT_ID"],
        client_secret=os.environ["OIDC_CLIENT_SECRET"],
        client_kwargs={"scope": "openid", "code_challenge_method": "S256"},
    )

    @app.get("/api/v1/auth/login")
    async def signin(request: Request):
        if (await client.load_server_metadata()).get("issuer") != issuer:
            raise HTTPException(503, "Identity provider unavailable")
        return await client.authorize_redirect(request, callback_url)

    @app.get("/api/v1/auth/callback")
    async def callback(request: Request, db=issue_transaction):
        try:
            token = await client.authorize_access_token(request)
        except (AuthlibBaseError, JoseError):
            raise HTTPException(401) from None
        claims = token.get("userinfo") or {}
        if not token.get("id_token") or claims.get("iss") != issuer or not claims.get("sub"):
            raise HTTPException(401)
        response = RedirectResponse("/")
        await issue(db, request, response, claims["iss"] + "|" + claims["sub"])
        return response
