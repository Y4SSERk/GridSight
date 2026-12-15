"""Authentication (password + opaque session tokens), RBAC and minimal audit logging.

- Passwords: stdlib scrypt (no extra dependency), constant-time verification.
- Sessions: random 256-bit tokens; only their SHA-256 is stored (a DB leak exposes no token).
- Access groups are derived server-side from the user's role, never supplied by clients.
- Equipment permissions come from user_equipment_access (read / ticket_create / ...).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import text

from gridsight.config import Settings, get_settings
from gridsight.storage.db import get_engine

if TYPE_CHECKING:
    from sqlalchemy.engine import Connection, Engine

ROLE_ACCESS_GROUPS: dict[str, list[str]] = {
    "technician": ["default", "technicians"],
    "supervisor": ["default", "technicians", "supervisors"],
    "admin": ["default", "technicians", "supervisors"],
}

EQUIPMENT_PERMISSIONS: tuple[str, ...] = ("read", "ticket_create")

_SCRYPT_N, _SCRYPT_R, _SCRYPT_P = 2**14, 8, 1


def _normalise_equipment_id(equipment_id: str) -> str:
    """Equipment IDs are matched upper-case (see Principal.can)."""
    eq_id = equipment_id.strip().upper()
    if not eq_id or len(eq_id) > 100:
        raise ValueError("Equipment ID must be 1-100 characters.")
    return eq_id


MIN_PASSWORD_LENGTH = 10


def hash_password(password: str) -> str:
    """Return a self-describing scrypt hash: scrypt$n$r$p$salt$digest (base64)."""
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode(), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=32
    )
    b64 = base64.b64encode
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${b64(salt).decode()}${b64(digest).decode()}"


def verify_password(password: str, stored: str) -> bool:
    """Constant-time password check; unknown/placeholder hash formats never verify."""
    try:
        algo, n, r, p, salt_b64, digest_b64 = stored.split("$")
        if algo != "scrypt":
            return False
        digest = hashlib.scrypt(
            password.encode(),
            salt=base64.b64decode(salt_b64),
            n=int(n),
            r=int(r),
            p=int(p),
            dklen=32,
        )
        return hmac.compare_digest(digest, base64.b64decode(digest_b64))
    except ValueError:
        return False


# Verified against when the username does not exist, so both paths cost one scrypt.
@lru_cache(maxsize=1)
def _dummy_hash() -> str:
    """Computed on first login only (not at import), then reused."""
    return hash_password("dummy-password-for-timing")


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


@dataclass(frozen=True)
class Principal:
    """Authenticated caller, resolved server-side from a session token."""

    user_id: UUID
    username: str
    role: str
    access_groups: list[str]
    equipment_permissions: dict[str, list[str]] = field(default_factory=dict)

    def can(self, equipment_id: str, permission: str) -> bool:
        return permission in self.equipment_permissions.get(equipment_id.strip().upper(), [])


class AuthError(PermissionError):
    """Authentication or authorization failure (maps to HTTP 401/403)."""


class LoginLockedError(AuthError):
    """Too many recent failed logins for this account from this client (maps to HTTP 429)."""


def audit(
    conn: Connection,
    user_id: UUID | None,
    action: str,
    resource_type: str | None = None,
    resource_id: str | None = None,
    details: dict[str, Any] | None = None,
    ip_address: str | None = None,
) -> None:
    """Append a minimal audit record inside the caller's transaction (no free-text content)."""
    conn.execute(
        text(
            """
            INSERT INTO audit_log (user_id, action, resource_type, resource_id, details, ip_address)
            VALUES (:user_id, :action, :rtype, :rid, :details, :ip)
            """
        ),
        {
            "user_id": user_id,
            "action": action,
            "rtype": resource_type,
            "rid": resource_id,
            "details": json.dumps(details or {}),
            "ip": ip_address[:45] if ip_address else None,
        },
    )


class AuthService:
    """Login/logout, session resolution and permission lookup against PostgreSQL."""

    def __init__(self, settings: Settings | None = None, engine: Engine | None = None) -> None:
        self.settings = settings or get_settings()
        self.engine = engine or get_engine(self.settings)

    def set_password(self, username: str, password: str) -> int:
        """Set a new password and close every open session of that user.

        A password change is what one does after a suspected compromise: a token stolen
        before it must stop working at once, not when it expires. Returns the number of
        sessions closed.
        """
        with self.engine.begin() as conn:
            user_id = conn.execute(
                text("UPDATE users SET password_hash = :h WHERE username = :u RETURNING id"),
                {"h": hash_password(password), "u": username},
            ).scalar()
            if user_id is None:
                raise AuthError(f"Unknown user {username!r}")
            closed = conn.execute(
                text("DELETE FROM sessions WHERE user_id = :uid"), {"uid": user_id}
            ).rowcount
            audit(conn, None, "PASSWORD_CHANGED", "user", username, {"sessions_closed": closed})
        return int(closed)

    def register_equipment(self, equipment_id: str, name: str, model: str, site: str) -> str:
        """Create or update an equipment record; returns the normalised (upper-case) ID."""
        eq_id = _normalise_equipment_id(equipment_id)
        with self.engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO equipment (equipment_id, name, model, site)
                    VALUES (:id, :name, :model, :site)
                    ON CONFLICT (equipment_id) DO UPDATE
                    SET name = EXCLUDED.name, model = EXCLUDED.model, site = EXCLUDED.site
                    """
                ),
                {"id": eq_id, "name": name, "model": model, "site": site},
            )
            audit(conn, None, "EQUIPMENT_REGISTERED", "equipment", eq_id)
        return eq_id

    def grant_equipment(self, username: str, equipment_id: str, permissions: list[str]) -> str:
        """Give a user these permissions on one equipment (replaces any earlier grant)."""
        eq_id = _normalise_equipment_id(equipment_id)
        perms = sorted(set(permissions))
        unknown = [p for p in perms if p not in EQUIPMENT_PERMISSIONS]
        allowed = ", ".join(EQUIPMENT_PERMISSIONS)
        if not perms:
            raise ValueError(f"No permission given; allowed: {allowed}")
        if unknown:
            raise ValueError(f"Unknown permission(s) {', '.join(unknown)}; allowed: {allowed}")
        with self.engine.begin() as conn:
            user = (
                conn.execute(
                    text("SELECT id, role FROM users WHERE username = :u"), {"u": username}
                )
                .mappings()
                .first()
            )
            if not user:
                raise AuthError(f"Unknown user {username!r}")
            if not conn.execute(
                text("SELECT 1 FROM equipment WHERE equipment_id = :e"), {"e": eq_id}
            ).first():
                raise ValueError(
                    f"Unknown equipment {eq_id!r}: register it first with add-equipment"
                )
            conn.execute(
                text(
                    """
                    INSERT INTO user_equipment_access (user_id, equipment_id, role, permissions)
                    VALUES (:u, :e, :role, CAST(:perms AS varchar[]))
                    ON CONFLICT (user_id, equipment_id) DO UPDATE
                    SET role = EXCLUDED.role, permissions = EXCLUDED.permissions
                    """
                ),
                {"u": user["id"], "e": eq_id, "role": user["role"], "perms": perms},
            )
            audit(
                conn,
                None,
                "EQUIPMENT_GRANTED",
                "equipment",
                eq_id,
                details={"username": username, "permissions": perms},
            )
        return eq_id

    def revoke_equipment(self, username: str, equipment_id: str) -> bool:
        """Remove a user's access to one equipment; False if there was none."""
        eq_id = _normalise_equipment_id(equipment_id)
        with self.engine.begin() as conn:
            res = conn.execute(
                text(
                    """
                    DELETE FROM user_equipment_access a USING users u
                    WHERE a.user_id = u.id AND u.username = :u AND a.equipment_id = :e
                    """
                ),
                {"u": username, "e": eq_id},
            )
            if res.rowcount:
                audit(
                    conn,
                    None,
                    "EQUIPMENT_REVOKED",
                    "equipment",
                    eq_id,
                    details={"username": username},
                )
            return bool(res.rowcount)

    def _recent_failures(self, username: str, client_ip: str | None) -> int:
        with self.engine.connect() as conn:
            return int(
                conn.execute(
                    text(
                        """
                        SELECT COUNT(*) FROM audit_log
                        WHERE action = 'LOGIN_FAILED' AND resource_id = :u
                          AND ip_address IS NOT DISTINCT FROM CAST(:ip AS varchar)
                          AND event_time > NOW() - make_interval(mins => :mins)
                        """
                    ),
                    {
                        "u": username,
                        "ip": client_ip[:45] if client_ip else None,
                        "mins": self.settings.login_lockout_minutes,
                    },
                ).scalar_one()
            )

    def login(
        self, username: str, password: str, client_ip: str | None = None
    ) -> tuple[str, Principal]:
        """Verify credentials and open a session. Returns (opaque token, principal).

        - Lockout: after `login_max_failures` failures within `login_lockout_minutes` from the
          same client IP, that IP is refused for that account (counted in the database, so it
          holds across processes). Keying on the IP stops brute force without letting anyone
          lock a colleague out from another machine.
        - Unknown users still pay the scrypt cost, so timing does not reveal valid usernames.
        - Failures are audited in their own transaction (never rolled back with the login).
        """
        if self._recent_failures(username, client_ip) >= self.settings.login_max_failures:
            raise LoginLockedError("Too many failed attempts; try again later")

        with self.engine.connect() as conn:
            row = (
                conn.execute(
                    text(
                        "SELECT id, username, role, password_hash, is_active FROM users "
                        "WHERE username = :u"
                    ),
                    {"u": username},
                )
                .mappings()
                .first()
            )
        ok = verify_password(password, row["password_hash"] if row else _dummy_hash())
        if not row or not row["is_active"] or not ok:
            with self.engine.begin() as conn:
                audit(
                    conn,
                    row["id"] if row else None,
                    "LOGIN_FAILED",
                    "user",
                    username,
                    ip_address=client_ip,
                )
            raise AuthError("Invalid credentials")

        groups = ROLE_ACCESS_GROUPS.get(row["role"], ["default"])
        token = secrets.token_urlsafe(32)
        with self.engine.begin() as conn:
            # The password was checked against a hash read before this transaction. Re-read it
            # with a row lock: a password change that committed in between makes this login
            # fail, and one that starts now waits until this session exists, then closes it.
            # Without this, a login racing `set_password` could leave a working session behind.
            current = (
                conn.execute(
                    text("SELECT password_hash, is_active FROM users WHERE id = :uid FOR SHARE"),
                    {"uid": row["id"]},
                )
                .mappings()
                .first()
            )
            if (
                current is None
                or not current["is_active"]
                or current["password_hash"] != row["password_hash"]
            ):
                raise AuthError("Invalid credentials")
            conn.execute(
                text(
                    """
                    INSERT INTO sessions (user_id, session_token_hash, access_groups, expires_at)
                    VALUES (:uid, :h, :groups, :exp)
                    """
                ),
                {
                    "uid": row["id"],
                    "h": _token_hash(token),
                    "groups": groups,
                    "exp": datetime.now(UTC) + timedelta(hours=self.settings.session_ttl_hours),
                },
            )
            audit(conn, row["id"], "LOGIN", "user", username, ip_address=client_ip)
            principal = self._principal(conn, row["id"], row["username"], row["role"], groups)
        return token, principal

    def logout(self, token: str) -> None:
        with self.engine.begin() as conn:
            conn.execute(
                text("DELETE FROM sessions WHERE session_token_hash = :h"),
                {"h": _token_hash(token)},
            )

    def authenticate(self, token: str) -> Principal:
        """Resolve a bearer token into a Principal, or raise AuthError."""
        if not token:
            raise AuthError("Missing credentials")
        with self.engine.connect() as conn:
            row = (
                conn.execute(
                    text(
                        """
                        SELECT u.id, u.username, u.role, s.access_groups
                        FROM sessions s JOIN users u ON u.id = s.user_id
                        WHERE s.session_token_hash = :h AND s.expires_at > NOW()
                          AND u.is_active
                        """
                    ),
                    {"h": _token_hash(token)},
                )
                .mappings()
                .first()
            )
            if not row:
                raise AuthError("Invalid or expired session")
            return self._principal(
                conn, row["id"], row["username"], row["role"], list(row["access_groups"])
            )

    def principal_for_user(self, user_id: UUID) -> Principal:
        """Resolve an active user's permissions for a channel that authenticated them itself.

        For channels with no bearer session (Telegram: the sender's account, linked once to the
        account with a one-time code issued to a logged-in session). Groups follow the role,
        as at login. Raises AuthError when the account is gone or deactivated.
        """
        with self.engine.connect() as conn:
            row = (
                conn.execute(
                    text("SELECT id, username, role FROM users WHERE id = :u AND is_active"),
                    {"u": user_id},
                )
                .mappings()
                .first()
            )
            if not row:
                raise AuthError("Account inactive or removed")
            groups = ROLE_ACCESS_GROUPS.get(row["role"], ["default"])
            return self._principal(conn, row["id"], row["username"], row["role"], groups)

    @staticmethod
    def _principal(
        conn: Connection, user_id: Any, username: str, role: str, groups: list[str]
    ) -> Principal:
        perms = conn.execute(
            text("SELECT equipment_id, permissions FROM user_equipment_access WHERE user_id = :u"),
            {"u": user_id},
        ).all()
        return Principal(
            user_id=UUID(str(user_id)),
            username=username,
            role=role,
            access_groups=groups,
            equipment_permissions={str(r[0]).upper(): [str(x) for x in r[1]] for r in perms},
        )
