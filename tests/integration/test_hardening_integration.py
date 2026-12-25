"""Integration tests for ingestion integrity, atomic tickets, and authentication (real Docker DB)."""

from __future__ import annotations

import hashlib
import shutil
import uuid
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from sqlalchemy import text

from gridsight.ingestion.pipeline import DocumentIngestionPipeline
from gridsight.mcp.server import MaintenanceMCPService
from gridsight.security.approval import ApprovalManager
from gridsight.security.auth import AuthError, AuthService
from gridsight.storage.postgres import PostgresStorageAdapter, RevisionConflictError
from gridsight.storage.qdrant import QdrantStorageAdapter

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.integration

TECH_ID = uuid.UUID("a0000000-0000-0000-0000-000000000001")
EQ = "PV-SITE-01"


def test_active_revision_cannot_be_overwritten_with_different_content(
    settings, tmp_path: Path, reference_pdf: Path
) -> None:
    pg = PostgresStorageAdapter(settings)
    active = pg.get_active_revision("PV-DOC-001")
    assert active is not None

    altered = tmp_path / "altered.pdf"
    shutil.copy(reference_pdf, altered)
    with altered.open("ab") as f:
        f.write(b"\n% different bytes, same label\n")

    with pytest.raises(RevisionConflictError):
        DocumentIngestionPipeline(settings=settings).ingest(
            altered, document_id="PV-DOC-001", revision=active["revision"]
        )

    after = pg.get_active_revision("PV-DOC-001")
    assert after is not None
    assert after["id"] == active["id"] and after["status"] == "active"
    assert pg.count_elements_by_revision(after["id"]) >= 15


def test_failed_ingestion_leaves_no_orphan_vectors_or_rows(settings, reference_pdf: Path) -> None:
    pipeline = DocumentIngestionPipeline(settings=settings)
    pg = PostgresStorageAdapter(settings)
    qdrant = QdrantStorageAdapter(settings)
    label = f"orphan-test-{uuid.uuid4().hex[:6]}"

    with (
        patch.object(pg, "activate_revision", side_effect=RuntimeError("boom")),
        patch.object(pipeline, "postgres", pg),
        pytest.raises(RuntimeError, match="boom"),
    ):
        pipeline.ingest(reference_pdf, document_id="PV-DOC-001", revision=label)

    with pg.engine.connect() as conn:
        rev_id, status = conn.execute(
            text(
                "SELECT id, status FROM document_revisions "
                "WHERE document_id = 'PV-DOC-001' AND revision = :r"
            ),
            {"r": label},
        ).one()
    assert status == "failed"
    assert pg.count_elements_by_revision(rev_id) == 0
    assert qdrant.count_revision_points(qdrant.TEXT_COLLECTION, rev_id) == 0
    assert qdrant.count_revision_points(qdrant.VISUAL_COLLECTION, rev_id) == 0


def _unique_ticket() -> tuple[str, str]:
    tag = uuid.uuid4().hex[:8]
    return f"Test atomique {tag}", f"Description de test {tag}"


def test_ticket_creation_is_atomic_single_use_and_idempotent(settings) -> None:
    approvals = ApprovalManager(settings)
    svc = MaintenanceMCPService(settings, approval_manager=approvals)
    title, desc = _unique_ticket()

    appr_id, token = approvals.create_approval_request(TECH_ID, EQ, "create_ticket", title, desc)
    # The raw token is never stored.
    with svc.engine.connect() as conn:
        stored = conn.execute(
            text("SELECT hmac_signature FROM approvals WHERE id = :i"), {"i": appr_id}
        ).scalar_one()
    assert token not in stored

    # Tampered content is rejected and does NOT consume the approval.
    bad = svc.create_ticket(EQ, title, desc + " (modified)", token, appr_id, TECH_ID)
    assert bad["status_code"] == "rejected"

    created = svc.create_ticket(EQ, title, desc, token, appr_id, TECH_ID)
    assert created["status_code"] == "created"

    # Replay of the same approval: idempotent duplicate, no second ticket.
    replay = svc.create_ticket(EQ, title, desc, token, appr_id, TECH_ID)
    assert replay["status_code"] == "already_exists"

    with svc.engine.begin() as conn:
        n = conn.execute(
            text("SELECT COUNT(*) FROM tickets WHERE title = :t"), {"t": title}
        ).scalar_one()
        assert n == 1
        # Once closed, the same issue may be reported again with a new approval.
        conn.execute(text("UPDATE tickets SET status = 'closed' WHERE title = :t"), {"t": title})
    appr2, token2 = approvals.create_approval_request(TECH_ID, EQ, "create_ticket", title, desc)
    assert svc.create_ticket(EQ, title, desc, token2, appr2, TECH_ID)["status_code"] == "created"


def test_login_session_and_permissions(settings) -> None:
    auth = AuthService(settings)
    username = f"it-{uuid.uuid4().hex[:8]}"
    with auth.engine.begin() as conn:
        uid = conn.execute(
            text(
                "INSERT INTO users (username, full_name, password_hash, role) "
                "VALUES (:u, 'Integration Test', 'x', 'technician') RETURNING id"
            ),
            {"u": username},
        ).scalar_one()
        conn.execute(
            text(
                "INSERT INTO user_equipment_access (user_id, equipment_id, role, permissions) "
                "VALUES (:u, :e, 'technician', ARRAY['read'])"
            ),
            {"u": uid, "e": EQ},
        )
    try:
        with pytest.raises(AuthError):
            auth.login(username, "no-password-set-yet")
        auth.set_password(username, "integration-pass-123")
        token, principal = auth.login(username, "integration-pass-123")
        assert principal.access_groups == ["default", "technicians"]
        assert principal.can(EQ, "read") and not principal.can(EQ, "ticket_create")

        with auth.engine.connect() as conn:
            stored = conn.execute(
                text("SELECT session_token_hash FROM sessions WHERE user_id = :u"), {"u": uid}
            ).scalar_one()
        assert stored == hashlib.sha256(token.encode()).hexdigest()

        assert auth.authenticate(token).user_id == principal.user_id
        auth.logout(token)
        with pytest.raises(AuthError):
            auth.authenticate(token)

        # A password change closes every open session (e.g. a token stolen before it).
        first, _ = auth.login(username, "integration-pass-123")
        second, _ = auth.login(username, "integration-pass-123")
        assert auth.set_password(username, "integration-pass-456") == 2
        for stale in (first, second):
            with pytest.raises(AuthError):
                auth.authenticate(stale)
        fresh, _ = auth.login(username, "integration-pass-456")
        assert auth.authenticate(fresh).user_id == principal.user_id
    finally:
        with auth.engine.begin() as conn:
            conn.execute(text("DELETE FROM users WHERE id = :u"), {"u": uid})


def test_purge_removes_old_superseded_revision_data_only(settings, reference_pdf: Path) -> None:
    """Scoped to a throwaway document so the developer's real data is never touched."""
    from minio.deleteobjects import DeleteObject

    from gridsight.maintenance import purge
    from gridsight.storage.minio import MinIOStorageAdapter

    doc = f"IT-PURGE-{uuid.uuid4().hex[:6].upper()}"
    pipeline = DocumentIngestionPipeline(settings=settings)
    pg = PostgresStorageAdapter(settings)
    qdrant = QdrantStorageAdapter(settings)
    ids = [
        pipeline.ingest(reference_pdf, document_id=doc, revision=r).revision_id
        for r in ("A", "B", "C")
    ]
    try:
        # C active, B superseded (kept: superseded_revisions_kept=1), A superseded (purged).
        report = purge(settings, document_ids=[doc], include_tables=False)
        assert report["revisions"] == 1 and report["elements"] >= 15
        rev_a, rev_b, rev_c = ids
        assert rev_a and rev_b and rev_c
        assert pg.count_elements_by_revision(rev_a) == 0
        assert qdrant.count_revision_points(qdrant.TEXT_COLLECTION, rev_a) == 0
        assert pg.count_elements_by_revision(rev_b) >= 15
        assert pg.count_elements_by_revision(rev_c) >= 15
        assert purge(settings, document_ids=[doc], include_tables=False)["revisions"] == 0

        # A draft belongs to a running ingestion; a day later that run was killed: purge it.
        ids.append(pg.create_revision(doc, "D", file_hash_sha256="0" * 64))
        assert purge(settings, document_ids=[doc], include_tables=False)["revisions"] == 0
        with pg.engine.begin() as conn:
            conn.execute(
                text(
                    "UPDATE document_revisions SET ingested_at = NOW() - INTERVAL '2 days' "
                    "WHERE id = :r"
                ),
                {"r": ids[-1]},
            )
        assert purge(settings, document_ids=[doc], include_tables=False)["revisions"] == 1
    finally:
        for rid in ids:
            if rid:
                qdrant.delete_revision_everywhere(rid)
        minio = MinIOStorageAdapter(settings)
        for prefix in (f"figures/{doc}/", f"originals/{doc}/"):
            objs = minio.client.list_objects(minio.BUCKET_DOCUMENTS, prefix=prefix, recursive=True)
            dels = [DeleteObject(o.object_name) for o in objs if o.object_name]
            if dels:
                list(minio.client.remove_objects(minio.BUCKET_DOCUMENTS, dels))
        with pg.engine.begin() as conn:
            conn.execute(
                text("UPDATE documents SET active_revision_id = NULL WHERE document_id = :d"),
                {"d": doc},
            )
            conn.execute(text("DELETE FROM documents WHERE document_id = :d"), {"d": doc})


def test_failed_logins_are_audited_and_lock_the_account(settings) -> None:
    auth = AuthService(settings)
    username = f"lock-{uuid.uuid4().hex[:8]}"
    with auth.engine.begin() as conn:
        uid = conn.execute(
            text(
                "INSERT INTO users (username, full_name, password_hash, role) "
                "VALUES (:u, 'Lockout Test', 'x', 'technician') RETURNING id"
            ),
            {"u": username},
        ).scalar_one()
    try:
        auth.set_password(username, "the-right-password")
        for _ in range(settings.login_max_failures):
            with pytest.raises(AuthError, match="Invalid credentials"):
                auth.login(username, "wrong-password!")
        with auth.engine.connect() as conn:
            failures = conn.execute(
                text(
                    "SELECT COUNT(*) FROM audit_log "
                    "WHERE action = 'LOGIN_FAILED' AND resource_id = :u"
                ),
                {"u": username},
            ).scalar_one()
        assert failures == settings.login_max_failures
        # Even the correct password is refused while locked out... from that client IP.
        with pytest.raises(AuthError, match="Too many failed attempts"):
            auth.login(username, "the-right-password")
        # The real user on another machine is not locked out by someone else's failures.
        token, _ = auth.login(username, "the-right-password", client_ip="10.0.0.42")
        assert token
    finally:
        with auth.engine.begin() as conn:
            conn.execute(text("DELETE FROM audit_log WHERE resource_id = :u"), {"u": username})
            conn.execute(text("DELETE FROM users WHERE id = :u"), {"u": uid})


def test_login_racing_a_password_change_gets_no_session(settings) -> None:
    """A password change committed between a login's check and its session insert wins."""
    import gridsight.security.auth as auth_mod

    auth = AuthService(settings)
    username = f"race-{uuid.uuid4().hex[:8]}"
    with auth.engine.begin() as conn:
        uid = conn.execute(
            text(
                "INSERT INTO users (username, full_name, password_hash, role) "
                "VALUES (:u, 'Race Test', 'x', 'technician') RETURNING id"
            ),
            {"u": username},
        ).scalar_one()
    try:
        auth.set_password(username, "old-password-123")
        real_verify = auth_mod.verify_password

        def verify_then_change(password: str, stored: str) -> bool:
            ok = real_verify(password, stored)  # the old password is right at this point...
            auth.set_password(username, "new-password-456")  # ...then it changes
            return ok

        with (
            patch.object(auth_mod, "verify_password", verify_then_change),
            pytest.raises(AuthError, match="Invalid credentials"),
        ):
            auth.login(username, "old-password-123")
        with auth.engine.connect() as conn:
            sessions = conn.execute(
                text("SELECT COUNT(*) FROM sessions WHERE user_id = :u"), {"u": uid}
            ).scalar_one()
        assert sessions == 0
        assert auth.login(username, "new-password-456")[0]  # the new password works
    finally:
        with auth.engine.begin() as conn:
            conn.execute(text("DELETE FROM sessions WHERE user_id = :u"), {"u": uid})
            conn.execute(text("DELETE FROM users WHERE id = :u"), {"u": uid})
