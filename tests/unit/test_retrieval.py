"""Unit tests for retrieval components."""

from __future__ import annotations

from unittest.mock import MagicMock
from uuid import UUID, uuid4

import pytest

from gridsight.domain.models import (
    ElementType,
    EmbeddingModelMismatchError,
    MatchType,
    RetrievedElement,
)
from gridsight.retrieval.service import RetrievalService
from gridsight.storage.postgres import PostgresStorageAdapter, extract_technical_identifiers
from gridsight.storage.qdrant import QdrantStorageAdapter

pytestmark = pytest.mark.unit


def test_extract_technical_identifiers():
    """Extracts fault codes, slots, switches, procedures, and table rows correctly."""
    query = (
        "En cas d'alarme AL-01 ou AL-02 sur le disque B03, vérifier le switch INV-01 "
        "et le contrôleur CTRL-B selon PROC-PV-01 et l'incident INC-104 (réf P05-TAB01-R02)."
    )
    identifiers = extract_technical_identifiers(query)

    assert "AL-01" in identifiers
    assert "AL-02" in identifiers
    assert "B03" in identifiers
    assert "INV-01" in identifiers
    assert "CTRL-B" in identifiers
    assert "PROC-PV-01" in identifiers
    assert "INC-104" in identifiers
    assert "P05-TAB01-R02" in identifiers

    # Case-insensitivity & normalization
    lower_query = "erreur al-05 détectée sur b01"
    lower_identifiers = extract_technical_identifiers(lower_query)
    assert lower_identifiers == ["AL-05", "B01"]

    # Plain query with no codes returns empty list
    plain_query = "Comment redémarrer la centrale PV en toute sécurité ?"
    assert extract_technical_identifiers(plain_query) == []


def test_postgres_lexical_empty_access_groups_returns_empty():
    """Empty access groups immediately return empty list without executing query."""
    adapter = PostgresStorageAdapter.__new__(PostgresStorageAdapter)
    adapter.engine = MagicMock()

    rev_id = uuid4()
    # Empty access groups
    res1 = adapter.search_lexical("contrôleur", rev_id, access_groups=[])
    assert res1 == []

    # Empty query
    res2 = adapter.search_lexical("", rev_id, access_groups=["technicians"])
    assert res2 == []

    # Engine was never touched
    adapter.engine.connect.assert_not_called()


def test_postgres_exact_identifier_empty_inputs_returns_empty():
    """Empty access groups or empty identifiers list immediately returns empty list."""
    adapter = PostgresStorageAdapter.__new__(PostgresStorageAdapter)
    adapter.engine = MagicMock()

    rev_id = uuid4()
    assert adapter.search_exact_identifiers([], rev_id, ["technicians"]) == []
    assert adapter.search_exact_identifiers(["AL-01"], rev_id, []) == []
    adapter.engine.connect.assert_not_called()


def test_qdrant_empty_access_groups_returns_empty():
    """Qdrant search methods fail-safe and return empty list when access groups is empty."""
    adapter = QdrantStorageAdapter.__new__(QdrantStorageAdapter)
    adapter.client = MagicMock()

    rev_id = uuid4()
    dummy_vec = [0.1] * 1024

    assert adapter.search_text(dummy_vec, rev_id, access_groups=[]) == []
    assert adapter.search_text([], rev_id, access_groups=["technicians"]) == []

    assert adapter.search_visual(dummy_vec, rev_id, access_groups=[]) == []
    assert adapter.search_visual([], rev_id, access_groups=["technicians"]) == []

    adapter.client.query_points.assert_not_called()


def test_model_mismatch_detection():
    """RetrievalService rejects revisions embedded by other models than the query embedder."""
    mock_pg = MagicMock()
    mock_pg.get_active_revisions.return_value = {
        uuid4(): {"document_id": "PV-DOC-001", "revision": "1.1", "embedding_model": "old|models"}
    }
    service = RetrievalService(
        postgres=mock_pg, embedder=MagicMock(model_id="BAAI/bge-m3|jinaai/jina-clip-v2")
    )

    with pytest.raises(EmbeddingModelMismatchError) as exc_info:
        service.resolve_scope(["technicians"], ["PV-DOC-001"])

    assert "Embedding model mismatch" in str(exc_info.value)
    assert "old|models" in str(exc_info.value)


def test_model_match_success():
    """Revisions embedded by the query embedder's models pass verification cleanly."""
    mock_pg = MagicMock()
    mock_pg.get_active_revisions.return_value = {
        uuid4(): {"document_id": "PV-DOC-001", "revision": "1.1", "embedding_model": "m|v"}
    }
    service = RetrievalService(postgres=mock_pg, embedder=MagicMock(model_id="m|v"))
    service.resolve_scope(["technicians"], ["PV-DOC-001"])  # does not raise


def test_revalidate_elements_filtering():
    """revalidate_elements rejects elements with mismatched revision, hash, or unauthorized access."""
    adapter = PostgresStorageAdapter.__new__(PostgresStorageAdapter)
    adapter.engine = MagicMock()

    active_rev = UUID("11111111-1111-1111-1111-111111111111")
    other_rev = UUID("22222222-2222-2222-2222-222222222222")

    # Mock database rows returned for element IDs
    mock_db_rows = [
        {
            "element_id": "EL-VALID",
            "revision_id": active_rev,
            "page_number": 3,
            "content_hash_sha256": "hash_valid",
            "access_groups": ["default", "technicians"],
        },
        {
            "element_id": "EL-TAMPERED-HASH",
            "revision_id": active_rev,
            "page_number": 4,
            "content_hash_sha256": "hash_db_authentic",
            "access_groups": ["default"],
        },
        {
            "element_id": "EL-SUPERSEDED",
            "revision_id": other_rev,
            "page_number": 5,
            "content_hash_sha256": "hash_old",
            "access_groups": ["default"],
        },
        {
            "element_id": "EL-SUPERVISOR-ONLY",
            "revision_id": active_rev,
            "page_number": 6,
            "content_hash_sha256": "hash_super",
            "access_groups": ["supervisors"],
        },
    ]

    mock_conn = MagicMock()
    mock_conn.execute.return_value.mappings.return_value.all.return_value = mock_db_rows
    adapter.engine.connect.return_value.__enter__.return_value = mock_conn

    candidates = [
        RetrievedElement(
            element_id="EL-VALID",
            revision_id=active_rev,
            document_id="PV-DOC-001",
            page_number=3,
            content_text="Valid text",
            element_type=ElementType.TEXT_PARA,
            score=0.95,
            match_type=MatchType.DENSE_TEXT,
            content_hash_sha256="hash_valid",
            access_groups=["technicians"],
        ),
        RetrievedElement(
            element_id="EL-TAMPERED-HASH",
            revision_id=active_rev,
            document_id="PV-DOC-001",
            page_number=4,
            content_text="Tampered text",
            element_type=ElementType.TEXT_PARA,
            score=0.90,
            match_type=MatchType.DENSE_TEXT,
            content_hash_sha256="hash_tampered_attacker",
            access_groups=["default"],
        ),
        RetrievedElement(
            element_id="EL-SUPERSEDED",
            revision_id=other_rev,
            document_id="PV-DOC-001",
            page_number=5,
            content_text="Old text",
            element_type=ElementType.TEXT_PARA,
            score=0.85,
            match_type=MatchType.DENSE_TEXT,
            content_hash_sha256="hash_old",
            access_groups=["default"],
        ),
        RetrievedElement(
            element_id="EL-SUPERVISOR-ONLY",
            revision_id=active_rev,
            document_id="PV-DOC-001",
            page_number=6,
            content_text="Confidential supervisor text",
            element_type=ElementType.TEXT_PARA,
            score=0.88,
            match_type=MatchType.DENSE_TEXT,
            content_hash_sha256="hash_super",
            access_groups=["supervisors"],
        ),
    ]

    # Revalidate as a technician
    revalidated = adapter.revalidate_elements(
        candidates=candidates,
        active_revision_ids=active_rev,
        authorized_access_groups=["technicians", "default"],
    )

    revalidated_ids = [r.element_id for r in revalidated]
    # Only EL-VALID should pass!
    assert revalidated_ids == ["EL-VALID"]
