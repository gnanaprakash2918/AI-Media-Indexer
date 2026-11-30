from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import secrets
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from fastapi import HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from packages.core.db.models import AuditLog, TenantApiKey

_LIBRARY_PATH_RE = re.compile(r"^/libraries/([0-9a-fA-F-]{36})(?:/|$)")
_FACE_PERSON_QUERY_RE = re.compile(
    r"\b(face|faces|person|people|speaker|identity|who is|appearance|reid|re-id)\b",
    re.IGNORECASE,
)


class AuthError(Exception):
    """Raised when JWT or API key authentication or tenant scoping fails."""

    def __init__(self, message: str, *, status_code: int = 401) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class AuthPrincipal:
    """Authenticated tenant subject and authorized library scopes."""

    subject: str
    auth_kind: str
    library_ids: frozenset[str]
    scopes: frozenset[str] = frozenset({"read", "write"})
    is_admin: bool = False

    def allows_library(self, library_id: UUID | str) -> bool:
        if self.is_admin or "*" in self.library_ids:
            return True
        return str(library_id).lower() in self.library_ids


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(val: str) -> bytes:
    pad = "=" * (-len(val) % 4)
    return base64.urlsafe_b64decode(val + pad)


def issue_jwt_token(
    subject: str,
    *,
    library_ids: Iterable[UUID | str] = (),
    secret: str,
    issuer: str = "ai-media-indexer",
    scopes: Iterable[str] = ("read", "write"),
    ttl_seconds: int = 3600,
    is_admin: bool = False,
) -> str:
    """Issue an HS256-signed JWT scoping claims to explicit library IDs."""
    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": subject,
        "iss": issuer,
        "iat": now,
        "exp": now + max(1, ttl_seconds),
        "library_ids": [str(x).lower() for x in library_ids],
        "scopes": list(scopes),
        "admin": bool(is_admin),
    }
    signing_input = (
        f"{_b64url_encode(json.dumps(header, separators=(',', ':')).encode('utf-8'))}."
        f"{_b64url_encode(json.dumps(payload, separators=(',', ':')).encode('utf-8'))}"
    )
    sig = hmac.new(secret.encode("utf-8"), signing_input.encode("ascii"), hashlib.sha256).digest()
    return f"{signing_input}.{_b64url_encode(sig)}"


def decode_jwt_token(
    token: str,
    *,
    secret: str,
    issuer: str | None = None,
) -> AuthPrincipal:
    """Verify an HS256 JWT and extract an AuthPrincipal."""
    parts = token.split(".")
    if len(parts) != 3:
        raise AuthError("Malformed JWT token", status_code=401)
    header_b64, payload_b64, sig_b64 = parts
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    try:
        actual_sig = _b64url_decode(sig_b64)
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception as exc:
        raise AuthError("Invalid JWT encoding", status_code=401) from exc

    if header.get("alg") != "HS256" or not hmac.compare_digest(actual_sig, expected_sig):
        raise AuthError("Invalid JWT signature", status_code=401)

    exp = payload.get("exp")
    if exp is not None and float(exp) < time.time():
        raise AuthError("Expired JWT token", status_code=401)
    if issuer and payload.get("iss") != issuer:
        raise AuthError("Invalid JWT issuer", status_code=401)

    libs: set[str] = set()
    if payload.get("library_id"):
        libs.add(str(payload["library_id"]).lower())
    for lid in payload.get("library_ids") or ():
        libs.add(str(lid).lower())

    return AuthPrincipal(
        subject=str(payload.get("sub") or "jwt-subject"),
        auth_kind="jwt",
        library_ids=frozenset(libs),
        scopes=frozenset(str(s) for s in (payload.get("scopes") or ("read", "write"))),
        is_admin=bool(payload.get("admin", False)),
    )


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_api_key(prefix: str = "ami_live") -> tuple[str, str, str]:
    """Return (raw_key, key_prefix, sha256_hash)."""
    token = secrets.token_urlsafe(24)
    raw = f"{prefix}_{token}"
    return raw, raw[:16], hash_api_key(raw)


def _match_static_api_key(
    raw_key: str,
    static_keys: Mapping[str, Mapping[str, Any]] | None,
) -> AuthPrincipal | None:
    if not static_keys or raw_key not in static_keys:
        return None
    meta = static_keys[raw_key]
    libs = {str(x).lower() for x in (meta.get("library_ids") or ())}
    if meta.get("library_id"):
        libs.add(str(meta["library_id"]).lower())
    return AuthPrincipal(
        subject=str(meta.get("subject") or "api-key"),
        auth_kind="api_key",
        library_ids=frozenset(libs),
        scopes=frozenset(str(s) for s in (meta.get("scopes") or ("read", "write"))),
        is_admin=bool(meta.get("admin", False)),
    )


async def verify_api_key(
    raw_key: str,
    *,
    session: AsyncSession | None = None,
    static_keys: Mapping[str, Mapping[str, Any]] | None = None,
) -> AuthPrincipal:
    static_match = _match_static_api_key(raw_key, static_keys)
    if static_match is not None:
        return static_match

    if session is None:
        raise AuthError("Invalid API key", status_code=401)

    digest = hash_api_key(raw_key)
    row = await session.scalar(
        select(TenantApiKey).where(
            TenantApiKey.key_hash == digest,
            TenantApiKey.is_active.is_(True),
        )
    )
    if row is None:
        raise AuthError("Invalid or revoked API key", status_code=401)
    if row.expires_at is not None:
        exp = row.expires_at
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=UTC)
        if exp < datetime.now(UTC):
            raise AuthError("Expired API key", status_code=401)

    return AuthPrincipal(
        subject=row.subject,
        auth_kind="api_key",
        library_ids=frozenset({str(row.library_id).lower()}),
        scopes=frozenset(str(s) for s in (row.scopes or ("read", "write"))),
        is_admin=False,
    )


async def authenticate_request(
    request: Request,
    *,
    session: AsyncSession | None = None,
) -> AuthPrincipal:
    """Authenticate an incoming FastAPI request when auth_enabled=True."""
    settings = getattr(request.app.state, "settings", None)
    auth_enabled = bool(
        getattr(
            request.app.state,
            "auth_enabled",
            getattr(settings, "auth_enabled", False) if settings is not None else False,
        )
    )
    if not auth_enabled:
        principal = AuthPrincipal(
            subject="anonymous",
            auth_kind="disabled",
            library_ids=frozenset({"*"}),
            scopes=frozenset({"read", "write"}),
            is_admin=True,
        )
        request.state.principal = principal
        return principal

    auth_header = request.headers.get("authorization") or ""
    api_key_header = request.headers.get("x-api-key") or request.query_params.get("api_key") or ""

    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        secret = str(
            getattr(
                request.app.state,
                "jwt_secret",
                getattr(settings, "jwt_secret", "") if settings is not None else "",
            )
        )
        issuer = getattr(settings, "jwt_issuer", None) if settings is not None else None
        principal = decode_jwt_token(token, secret=secret, issuer=issuer)
        request.state.principal = principal
        return principal

    if api_key_header:
        static_keys = getattr(request.app.state, "static_api_keys", None)
        principal = await verify_api_key(
            api_key_header.strip(),
            session=session,
            static_keys=static_keys,
        )
        request.state.principal = principal
        return principal

    raise AuthError("Missing Bearer token or X-API-Key credentials", status_code=401)


def extract_requested_library_id(request: Request) -> str | None:
    match = _LIBRARY_PATH_RE.match(request.url.path)
    if match:
        return match.group(1).lower()
    qp = request.query_params.get("library_id")
    return qp.lower() if qp else None


def ensure_library_authorized(request: Request, library_id: UUID | str) -> AuthPrincipal:
    """Assert that request.state.principal is allowed to access `library_id`."""
    principal: AuthPrincipal | None = getattr(request.state, "principal", None)
    settings = getattr(request.app.state, "settings", None)
    auth_enabled = bool(
        getattr(
            request.app.state,
            "auth_enabled",
            getattr(settings, "auth_enabled", False) if settings is not None else False,
        )
    )
    if not auth_enabled:
        return principal or AuthPrincipal(
            subject="anonymous",
            auth_kind="disabled",
            library_ids=frozenset({"*"}),
            is_admin=True,
        )
    if principal is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
        )
    if not principal.allows_library(library_id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Principal {principal.subject!r} is not authorized for library {library_id}",
        )
    return principal


def is_face_or_person_query(query: str | None) -> bool:
    return bool(query and _FACE_PERSON_QUERY_RE.search(query))


async def record_audit_log(
    session: AsyncSession,
    *,
    library_id: UUID | None,
    actor_id: str,
    action: str,
    resource_type: str,
    resource_id: str | None = None,
    query_text: str | None = None,
    client_ip: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> AuditLog:
    """Persist an immutable entry into Postgres `audit_logs`."""
    entry = AuditLog(
        library_id=library_id,
        actor_id=actor_id,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        query_text=query_text,
        client_ip=client_ip,
        metadata_json=dict(metadata or {}),
    )
    session.add(entry)
    await session.flush()
    return entry
