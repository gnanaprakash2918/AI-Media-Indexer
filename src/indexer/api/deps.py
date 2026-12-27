import re
from secrets import compare_digest
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import func, select

from indexer.db import tables as t
from indexer.db.scope import latest_revision, scope, within  # noqa: F401 - public route helpers
from indexer.db.session import engine, settings

# Keep the original principal ID so existing saved searches and edits remain scoped.
LOCAL_OWNER = "fixture:reviewer"

router = APIRouter(prefix="/api/v1")
library = APIRouter(prefix="/api/v1/libraries/{library_id}")
actions = {
    "viewer": ["read"],
    "reviewer": ["read", "review", "import", "edit"],
    "operator": ["import", "operate"],
    "administrator": ["admin"],
}


def request_engine(request: Request):
    return getattr(request.state, "database", engine)


async def transaction(request: Request):
    async with request_engine(request).begin() as db:
        yield db


def local_client(request: Request) -> bool:
    """The development UI and API can use different loopback ports."""
    if (
        settings.profile != "fixture"
        or not request.client
        or request.client.host not in ("127.0.0.1", "::1")
    ):
        return False
    origins = request.headers.getlist("origin")
    if not origins:
        return True  # CLI and same-origin reads can omit Origin.
    if len(origins) != 1:
        return False
    if not re.fullmatch(r"https?://(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]{1,5})?", origins[0]):
        return False
    try:
        return urlsplit(origins[0]).port != 0
    except ValueError:
        return False


async def current(request: Request, db=Depends(transaction)):
    try:
        sid = UUID(request.cookies.get("indexer", ""))
    except ValueError:
        raise HTTPException(401) from None
    statement = (
        select(t.sessions)
        .join(t.principals)
        .where(t.sessions.c.id == sid, t.sessions.c.expires_at > func.now())
    )
    if settings.auth_mode in ("local", "fixture") and not local_client(request):
        raise HTTPException(401)
    if settings.auth_mode == "local":
        statement = statement.where(t.principals.c.subject_ref == LOCAL_OWNER)
    elif settings.auth_mode == "oidc":
        issuer = getattr(request.app.state, "oidc_issuer", None)
        if not issuer:
            raise HTTPException(401)
        statement = statement.where(
            t.principals.c.subject_ref.startswith(issuer + "|", autoescape=True)
        )
    else:
        statement = statement.where(t.principals.c.subject_ref.startswith("fixture:"))
    row = (await db.execute(statement)).mappings().first()
    if not row:
        raise HTTPException(401)
    if request.method not in ("HEAD", "GET") and not compare_digest(
        row.csrf, request.headers.get("X-CSRF", "")
    ):
        raise HTTPException(403)
    return row


async def membership_rows(db, principal, library_id=None, *, exclusive=False):
    sql = (
        select(t.libraries, t.memberships.c.role)
        .join(t.memberships)
        .where(t.memberships.c.principal_id == principal, t.memberships.c.state == "active")
        .order_by(t.libraries.c.title)
    )
    if library_id:
        # Lock the library before a handler can lock a revision, job or track.
        # Deletion and publication use the same order. PostgreSQL is otherwise
        # free to lock the revision first in a joined playback permission query.
        sql = sql.where(t.libraries.c.id == library_id).with_for_update(
            read=not exclusive, of=t.libraries
        )
    return (await db.execute(sql)).mappings().all()


def require(action, *, exclusive=False):
    async def authorize(library_id: UUID, db=Depends(transaction), session=Depends(current)):
        rows = await membership_rows(
            db, session.principal_id, library_id, exclusive=exclusive or action == "edit"
        )
        if not rows:
            raise HTTPException(404)
        row = rows[0]
        if action not in actions[row.role]:
            raise HTTPException(403)
        return {
            "tenant_id": row.tenant_id,
            "library_id": library_id,
            "principal_id": session.principal_id,
            "role": row.role,
            "epoch": row.epoch,
        }

    return authorize


# Finite JSON reads can finish the transaction before sending the response.
# Reuse the same dependency for the endpoint, session and library lock.
read_db = Depends(transaction, scope="function")


def read_access(action, *, exclusive=False):
    authorize = require(action, exclusive=exclusive)

    async def reader(request: Request, library_id: UUID, db=read_db):
        return await authorize(library_id, db, await current(request, db))

    return reader
