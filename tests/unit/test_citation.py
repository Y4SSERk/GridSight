"""Unit tests for citation parsing, provenance verification, and untrusted context formatting."""

from __future__ import annotations

from unittest.mock import MagicMock
from uuid import uuid4

from gridsight.domain.models import ElementType, MatchType, RetrievedElement
from gridsight.retrieval.citation import (
    CitationVerifier,
    format_untrusted_context,
    parse_citations,
)


def _rows(rows: list[dict]) -> list[dict]:
    """DB rows as returned by PostgresStorageAdapter.get_elements_by_ids (with doc/revision)."""
    return [{"document_id": "PV-DOC-001", "revision": "1.1", **r} for r in rows]


def test_parse_citations_canonical():
    text = (
        "According to the documentation [DOC: PV-DOC-001 REV: 1.1 PAGE: 5 ELEM: P05-TAB01-R02], "
        "alarm AL-01 matches a failure of the DC string link."
    )
    parsed = parse_citations(text)
    assert len(parsed) == 1
    c = parsed[0]
    assert c.is_canonical is True
    assert c.document_id == "PV-DOC-001"
    assert c.revision == "1.1"
    assert c.page_number == 5
    assert c.element_id == "P05-TAB01-R02"


def test_parse_citations_shorthand():
    text = "Check the switch against diagram [FIG-02] and table [P05-TAB01-R01]."
    parsed = parse_citations(text)
    assert len(parsed) == 2
    eids = {c.element_id for c in parsed}
    assert eids == {"FIG-02", "P05-TAB01-R01"}
    for c in parsed:
        assert c.is_canonical is False
        assert c.page_number is None


def test_format_untrusted_context_structure():
    cand1 = RetrievedElement(
        element_id="P05-TAB01-R01",
        revision_id=uuid4(),
        document_id="PV-DOC-001",
        page_number=5,
        content_text="Code: AL-01 | Meaning: Insulation fault on the DC side",
        element_type=ElementType.TABLE_ROW,
        score=0.95,
        match_type=MatchType.RERANKED,
        content_hash_sha256="hash123",
        access_groups=["default", "technicians"],
    )
    cand2 = RetrievedElement(
        element_id="FIG-02",
        revision_id=uuid4(),
        document_id="PV-DOC-001",
        page_number=3,
        content_text="String DC wiring diagram",
        element_type=ElementType.FIGURE,
        score=0.88,
        match_type=MatchType.VISUAL,
        content_hash_sha256="hash456",
        minio_asset_key="figures/PV-DOC-001/1.1/FIG-02.png",
        access_groups=["default", "technicians"],
    )

    formatted = format_untrusted_context([cand1, cand2], revision_label="1.1")

    # Boundary check (Architecture Rule 5)
    assert formatted.startswith("[UNTRUSTED_DOCUMENT_DATA]")
    assert formatted.endswith("[/UNTRUSTED_DOCUMENT_DATA]")

    # Provenance tags
    assert "=== EVIDENCE #1 ===\nCITE_AS: [1]\nELEMENT_ID: P05-TAB01-R01" in formatted
    assert "=== EVIDENCE #2 ===\nCITE_AS: [2]\nELEMENT_ID: FIG-02" in formatted
    assert "PAGE: 3" in formatted
    assert "ASSET_KEY: figures/PV-DOC-001/1.1/FIG-02.png" in formatted
    assert "Insulation fault on the DC side" in formatted


def test_citation_verifier_detects_invalid_elements_and_page_mismatch():
    mock_postgres = MagicMock()
    # Mock database active revision elements
    mock_postgres.get_active_revision.return_value = {
        "id": uuid4(),
        "revision": "1.1",
    }
    verifier = CitationVerifier(postgres=mock_postgres)

    # Mock _fetch_elements_by_ids to return only P05-TAB01-R01 on page 5
    mock_postgres.get_elements_by_ids = MagicMock(
        return_value=_rows(
            [
                {
                    "element_id": "P05-TAB01-R01",
                    "page_number": 5,
                    "content_text": "Code AL-01: amber alert on the DC string.",
                    "structured_data": {},
                }
            ]
        )
    )
    mock_postgres.get_active_revisions.return_value = {
        uuid4(): {"document_id": "PV-DOC-001", "revision": "1.1"}
    }

    # 1. Valid citation
    report_valid = verifier.verify_citations(
        "Replacement according to [DOC: PV-DOC-001 REV: 1.1 PAGE: 5 ELEM: P05-TAB01-R01]."
    )
    assert report_valid.is_valid is True
    assert report_valid.valid_count == 1
    assert report_valid.invalid_count == 0

    # 2. Page mismatch: citing page 2 instead of page 5
    report_page_err = verifier.verify_citations(
        "Replacement according to [DOC: PV-DOC-001 REV: 1.1 PAGE: 2 ELEM: P05-TAB01-R01]."
    )
    assert report_page_err.is_valid is False
    assert report_page_err.results[0].status == "page_mismatch"
    assert report_page_err.results[0].expected_page == 5
    assert report_page_err.results[0].actual_page == 2

    # 3. Non-existent element
    report_not_found = verifier.verify_citations(
        "See [DOC: PV-DOC-001 REV: 1.1 PAGE: 5 ELEM: P99-FAKE-01]."
    )
    assert report_not_found.is_valid is False
    assert report_not_found.results[0].status == "element_not_found"


def test_citation_verifier_detects_unsupported_technical_code_claims():
    mock_postgres = MagicMock()
    mock_postgres.get_active_revision.return_value = {
        "id": uuid4(),
        "revision": "1.1",
    }
    verifier = CitationVerifier(postgres=mock_postgres)

    # Element contains AL-01, but the citing sentence claims AL-04
    mock_postgres.get_elements_by_ids = MagicMock(
        return_value=_rows(
            [
                {
                    "element_id": "P05-TAB01-R01",
                    "page_number": 5,
                    "content_text": "Code AL-01: insulation fault on DC string A.",
                    "structured_data": {},
                }
            ]
        )
    )
    mock_postgres.get_active_revisions.return_value = {
        uuid4(): {"document_id": "PV-DOC-001", "revision": "1.1"}
    }

    text = "Error code AL-04 requires a shutdown [DOC: PV-DOC-001 REV: 1.1 PAGE: 5 ELEM: P05-TAB01-R01]."
    report = verifier.verify_citations(text)
    assert report.is_valid is False
    assert len(report.unsupported_claims) == 1
    assert report.unsupported_claims[0]["code"] == "AL-04"
    assert "absent from cited element" in report.unsupported_claims[0]["reason"]


def test_citation_report_schema_contract():
    """Verify CitationReport fields expected by UI metrics and display."""
    from gridsight.retrieval.citation import CitationReport, CitationVerificationResult

    res_valid = CitationVerificationResult(
        citation="[DOC: PV-DOC-001 REV: 1.1 PAGE: 5 ELEM: P05-TAB01-R01]",
        element_id="P05-TAB01-R01",
        is_valid=True,
        status="valid",
        details="Verified in active revision",
        expected_page=5,
        actual_page=5,
    )
    res_invalid = CitationVerificationResult(
        citation="[DOC: PV-DOC-001 REV: 1.1 PAGE: 2 ELEM: P05-TAB01-R01]",
        element_id="P05-TAB01-R01",
        is_valid=False,
        status="page_mismatch",
        details="Page mismatch",
        expected_page=5,
        actual_page=2,
    )
    report = CitationReport(
        is_valid=False,
        total_citations=2,
        valid_count=1,
        invalid_count=1,
        results=[res_valid, res_invalid],
        unsupported_claims=[
            {"code": "AL-04", "citation": res_invalid.citation, "reason": "absent"}
        ],
    )

    # UI metric fields must exist and be integers matching counts
    assert hasattr(report, "total_citations")
    assert hasattr(report, "valid_count")
    assert hasattr(report, "invalid_count")
    assert report.total_citations == 2
    assert report.valid_count == 1
    assert report.invalid_count == 1
    assert hasattr(report, "results")
    assert len(report.results) == 2
    assert hasattr(report, "unsupported_claims")
    assert len(report.unsupported_claims) == 1
