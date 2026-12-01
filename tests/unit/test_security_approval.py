"""Unit tests for cryptographic HMAC approval token generation and content hashing."""

from __future__ import annotations

from uuid import uuid4

from gridsight.security.approval import (
    compute_content_hash,
    compute_idempotency_hash,
    sign_approval_token,
)


def test_compute_content_hash_deterministic():
    h1 = compute_content_hash("PV-SITE-01", "Titre A", "Description 1")
    h2 = compute_content_hash("pv-site-01", "Titre A", "Description 1")
    assert h1 == h2
    assert len(h1) == 64

    # Any change modifies hash
    h3 = compute_content_hash("PV-SITE-01", "Titre B", "Description 1")
    assert h1 != h3


def test_compute_idempotency_hash_deterministic():
    content_hash = "abc123def456"
    h1 = compute_idempotency_hash("PV-SITE-01", "Remplacement", content_hash)
    h2 = compute_idempotency_hash("pv-site-01", "Remplacement", content_hash)
    assert h1 == h2
    assert len(h1) == 64


def test_sign_approval_token_and_tamper_detection():
    secret = "test_super_secret_key"
    appr_id = uuid4()
    content_hash = "1111222233334444555566667777888899990000aaaabbbbccccddddeeeeffff"
    token = "random-single-use-token"

    digest = sign_approval_token(secret, appr_id, content_hash, token)
    assert len(digest) == 64  # SHA-256 hex digest
    assert token not in digest  # the stored value never contains the token

    assert digest != sign_approval_token(secret, uuid4(), content_hash, token)
    assert digest != sign_approval_token(secret, appr_id, "different_hash", token)
    assert digest != sign_approval_token(secret, appr_id, content_hash, "guessed-token")
    assert digest != sign_approval_token("other-secret", appr_id, content_hash, token)
