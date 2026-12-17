"""Evidence-number citations ([1], [2, 3]) are expanded into canonical, verifiable citations."""

from __future__ import annotations

from unittest.mock import MagicMock
from uuid import uuid4

from gridsight.domain.models import ElementType, MatchType, RetrievedElement
from gridsight.retrieval.citation import (
    CitationReport,
    CitationVerifier,
    expand_numbered_citations,
    with_unresolved_references,
)

REV = uuid4()


def _el(eid: str, page: int) -> RetrievedElement:
    return RetrievedElement(
        element_id=eid,
        revision_id=REV,
        document_id="PV-DOC-001",
        page_number=page,
        content_text="x",
        element_type=ElementType.TEXT_PARA,
        score=1.0,
        match_type=MatchType.HYBRID,
        content_hash_sha256="h",
    )


ELEMENTS = [_el("P05-TAB01-R01", 5), _el("P06-PARA-02", 6), _el("FIG-02", 3)]
C1 = "[DOC: PV-DOC-001 REV: 1.1 PAGE: 5 ELEM: P05-TAB01-R01]"
C2 = "[DOC: PV-DOC-001 REV: 1.1 PAGE: 6 ELEM: P06-PARA-02]"
C3 = "[DOC: PV-DOC-001 REV: 1.1 PAGE: 3 ELEM: FIG-02]"


def _expand(text: str) -> tuple[str, list[str]]:
    return expand_numbered_citations(text, ELEMENTS, {REV: "1.1"})


def test_single_and_list_references_expand_in_order() -> None:
    out, unresolved = _expand("Check the DC string [1]. Replace the fuse [2, 3].")
    assert out == f"Check the DC string {C1}. Replace the fuse {C2} {C3}."
    assert unresolved == []


def test_ranges_keywords_and_adjacent_references() -> None:
    out, _ = _expand("A [1-3] B [#2] C (Evidence 3) D [EVIDENCE #1][2] E [1 and 3]")
    assert out == f"A {C1} {C2} {C3} B {C2} C {C3} D {C1}{C2} E {C1} {C3}"


def test_unknown_number_is_kept_and_reported() -> None:
    out, unresolved = _expand("Step [9], then [2].")
    assert out == f"Step [9], then {C2}."
    assert unresolved == ["[9]"]


def test_plain_parentheses_and_canonical_citations_are_untouched() -> None:
    text = f"Step (1) then (2). Already cited {C1}. Code [AL-01]."
    assert _expand(text) == (text, [])


def test_unresolved_references_invalidate_the_report() -> None:
    report = with_unresolved_references(
        CitationReport(is_valid=True, has_citations=True, total_citations=1, valid_count=1),
        ["[9]", "[9]"],
    )
    assert report.is_valid is False
    assert report.verification_status == "invalid_citations"
    assert report.total_citations == 2
    assert report.invalid_count == 1
    assert report.results[-1].status == "unknown_evidence_number"
    assert with_unresolved_references(CitationReport(), []) == CitationReport()


def test_expanded_citations_verify_against_the_database() -> None:
    pg = MagicMock()
    pg.get_elements_by_ids.return_value = [
        {
            "element_id": "P05-TAB01-R01",
            "document_id": "PV-DOC-001",
            "revision": "1.1",
            "page_number": 5,
            "content_text": "Code AL-01: insulation fault on the DC side",
            "structured_data": {},
        }
    ]
    text, unresolved = _expand("Alarm AL-01 signals an insulation fault on the DC side [1].")
    report = CitationVerifier(pg).verify_citations(text, active_revision_ids=[REV])
    assert unresolved == []
    assert report.is_valid is True
    assert report.verification_status == "citations_verified"


def test_answer_without_citations_does_not_count_as_verified() -> None:
    from gridsight.evaluation.harness import run_evaluation

    dataset = {"cases": [{"id": "R", "kind": "retrieval", "query": "AL-01 ?",
                          "relevant": ["X"], "must_contain": []}]}  # fmt: skip
    retrieval = MagicMock()
    retrieval.search_hybrid.return_value = [ELEMENTS[0]]
    orchestrator = MagicMock()
    orchestrator.run.return_value = {"final_response": "ok", "citation_report": CitationReport()}
    summary = run_evaluation(dataset, retrieval=retrieval, orchestrator=orchestrator).summary()
    assert summary["citation_validity"] == 0.0
    assert "citations: no_citations" in summary["failures"][0]["reason"]


def test_clean_model_answer_removes_echoed_scaffolding() -> None:
    from gridsight.retrieval.citation import clean_model_answer

    raw = (
        "=== RECAPITULATION ===\n"
        "According to the documentation [HIST: PV-DOC-001 (Revision 1.1)], AL-04 affects the output [2].\n"
        "\n"
        "[1] === EVIDENCE #1 ===\n"
        "=== EVIDENCE #1 ===\n"
        "CITE_AS: [1]\n"
        "ELEMENT_ID: P07-TAB03-R11\n"
        "TYPE: table_row\n"
        "CONTENT:\n"
        "ID: Q11 | Question: Which alert affects the output?\n"
        "\n"
        "[UNTRUSTED_DOCUMENT_DATA]\n"
        "History: INC-125 [HIST: INC-125].\n"
        "  * indented detail\n"
    )
    out = clean_model_answer(raw, {"[HIST: INC-125]"})
    assert out == (
        "According to the documentation, AL-04 affects the output [2].\n\n[1]\n\n"
        "History: INC-125 [HIST: INC-125].\n  * indented detail"
    )
    text, _ = _expand(out)
    assert "CITE_AS" not in text and "P07-TAB03-R11" not in text


def test_repeated_citations_are_collapsed() -> None:
    out, _ = _expand("AL-01 [1][1] puis [1] [1].")
    assert out == f"AL-01 {C1} puis {C1}."


def test_canonical_citation_accepts_a_reprocessed_revision_label() -> None:
    """`ingest-kb --reprocess` labels revisions "1.0+<timestamp>": they must still parse."""
    from gridsight.retrieval.citation import CANONICAL_CITATION_PATTERN

    text = "Undersized diodes fail [DOC: IEA-PVPS-FS REV: 1.0+202612141937 PAGE: 51 ELEM: P51-R06]."
    match = CANONICAL_CITATION_PATTERN.search(text)
    assert match is not None
    assert match["rev"] == "1.0+202612141937" and match["elem_id"] == "P51-R06"


def test_lenticular_bracket_references_expand_like_square_ones() -> None:
    # gpt-oss (Groq) cites as 【1】; unrecognized, such answers counted as uncited.
    out, unresolved = _expand("Check the DC string 【1】. Replace the fuse 【2】【3】.")
    assert out == f"Check the DC string {C1}. Replace the fuse {C2}{C3}."
    assert unresolved == []
    _, unresolved = _expand("Unknown 【9】.")
    assert unresolved == ["【9】"]


def test_evaluation_reports_answer_metrics_per_provider() -> None:
    from gridsight.evaluation.harness import run_evaluation
    from gridsight.orchestration.model_chain import MODEL_PROVIDERS

    dataset = {"cases": [{"id": f"R{i}", "kind": "retrieval", "query": "AL-01 ?",
                          "relevant": ["X"], "must_contain": []} for i in range(3)]}  # fmt: skip
    retrieval = MagicMock()
    retrieval.search_hybrid.return_value = [ELEMENTS[0]]
    runs = iter([("groq", True), ("ollama", False), ("groq", True)])

    def run(**_: object) -> dict[str, object]:
        provider, valid = next(runs)
        sink = MODEL_PROVIDERS.get()
        assert sink is not None
        sink.append(provider)
        report = CitationReport(is_valid=valid, has_citations=valid, total_citations=int(valid))
        return {"final_response": "ok", "citation_report": report}

    orchestrator = MagicMock()
    orchestrator.run.side_effect = run
    summary = run_evaluation(dataset, retrieval=retrieval, orchestrator=orchestrator).summary()
    assert summary["by_provider"] == {
        "groq": {"cases": 2, "answer_exactness": 1.0, "citation_validity": 1.0},
        "ollama": {"cases": 1, "answer_exactness": 1.0, "citation_validity": 0.0},
    }
    assert MODEL_PROVIDERS.get() is None
