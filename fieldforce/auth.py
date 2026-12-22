"""Microsoft Entra ID role-based access.

In ``AUTH_MODE=azure`` bearer tokens are validated against the tenant's JWKS
(signature, audience, issuer, expiry) and roles come from the ``roles`` claim,
i.e. the App Roles defined on the API app registration.

In ``AUTH_MODE=mock`` a token looks like ``mock:<user>:<role>[,<role>]`` so the
access rules can be exercised locally, e.g. ``mock:asha:technician``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

from .config import settings

# App Roles (match the "value" of the App Roles on the Entra app registration)
TECHNICIAN = "technician"
SUPERVISOR = "supervisor"
CUSTOMER = "customer"
ADMIN = "admin"
ALL_ROLES = {TECHNICIAN, SUPERVISOR, CUSTOMER, ADMIN}
INTERNAL_ROLES = {TECHNICIAN, SUPERVISOR, ADMIN}


class AuthError(Exception):
    pass


@dataclass(frozen=True)
class Principal:
    user_id: str
    name: str
    roles: frozenset[str] = field(default_factory=frozenset)

    @property
    def is_internal(self) -> bool:
        return bool(self.roles & INTERNAL_ROLES)

    def has_any(self, *roles: str) -> bool:
        return bool(self.roles & set(roles))

    def can_read(self, allowed_roles: list[str] | set[str] | tuple[str, ...]) -> bool:
        """Document-level security trimming: admin sees everything."""
        return ADMIN in self.roles or bool(self.roles & set(allowed_roles))


def _parse_mock(token: str) -> Principal:
    parts = token.split(":")
    if len(parts) != 3 or parts[0] != "mock":
        raise AuthError("mock token must look like mock:<user>:<role>[,<role>]")
    roles = frozenset(r.strip() for r in parts[2].split(",") if r.strip())
    unknown = roles - ALL_ROLES
    if unknown or not roles:
        raise AuthError(f"unknown roles: {sorted(unknown) or 'none'}")
    return Principal(user_id=parts[1], name=parts[1], roles=roles)


@lru_cache(maxsize=1)
def _jwks_client():
    import jwt  # PyJWT

    url = f"https://login.microsoftonline.com/{settings.entra_tenant_id}/discovery/v2.0/keys"
    return jwt.PyJWKClient(url, cache_keys=True)


def _parse_entra(token: str) -> Principal:
    import jwt

    if not (settings.entra_tenant_id and settings.entra_client_id):
        raise AuthError("ENTRA_TENANT_ID and ENTRA_CLIENT_ID must be set for AUTH_MODE=azure")
    try:
        key = _jwks_client().get_signing_key_from_jwt(token).key
        claims = jwt.decode(
            token,
            key,
            algorithms=["RS256"],
            audience=[settings.entra_client_id, f"api://{settings.entra_client_id}"],
            issuer=f"https://login.microsoftonline.com/{settings.entra_tenant_id}/v2.0",
            options={"require": ["exp", "iat", "aud", "iss"]},
        )
    except Exception as exc:  # signature, expiry, audience, issuer ...
        raise AuthError(f"invalid token: {exc}") from exc
    roles = frozenset(claims.get("roles", [])) & ALL_ROLES
    if not roles:
        raise AuthError("token carries no application role for this API")
    return Principal(
        user_id=claims.get("oid", claims.get("sub", "unknown")),
        name=claims.get("name", claims.get("preferred_username", "user")),
        roles=roles,
    )


def authenticate(authorization: str | None) -> Principal:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise AuthError("missing bearer token")
    token = authorization.split(" ", 1)[1].strip()
    if settings.auth_mode == "azure":
        return _parse_entra(token)
    return _parse_mock(token)
