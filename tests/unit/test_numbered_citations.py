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
    out, unresolved = _expand("Vérifier le chemin FC [1]. Remplacer la jarretière [2, 3].")
    assert out == f"Vérifier le chemin FC {C1}. Remplacer la jarretière {C2} {C3}."
    assert unresolved == []


def test_ranges_keywords_and_adjacent_references() -> None:
    out, _ = _expand("A [1-3] B [#2] C (Preuve 3) D [EVIDENCE #1][2] E [1 et 3]")
    assert out == f"A {C1} {C2} {C3} B {C2} C {C3} D {C1}{C2} E {C1} {C3}"


def test_unknown_number_is_kept_and_reported() -> None:
    out, unresolved = _expand("Étape [9], puis [2].")
    assert out == f"Étape [9], puis {C2}."
    assert unresolved == ["[9]"]


def test_plain_parentheses_and_canonical_citations_are_untouched() -> None:
    text = f"Étape (1) puis (2). Déjà cité {C1}. Code [AL-01]."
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
            "content_text": "Code AL-01 : chemin FC dégradé",
            "structured_data": {},
        }
    ]
    text, unresolved = _expand("L'alarme AL-01 signale un chemin FC dégradé [1].")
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
        "Selon la documentation [HIST: PV-DOC-001 (Revision 1.1)], AL-04 touche la capacité [2].\n"
        "\n"
        "[1] === EVIDENCE #1 ===\n"
        "=== EVIDENCE #1 ===\n"
        "CITE_AS: [1]\n"
        "ELEMENT_ID: P07-TAB03-R11\n"
        "TYPE: table_row\n"
        "CONTENT:\n"
        "ID: Q11 | Question: Quelle alerte touche la capacite ?\n"
        "\n"
        "[UNTRUSTED_DOCUMENT_DATA]\n"
        "Historique : INC-125 [HIST: INC-125].\n"
        "  * détail indenté\n"
    )
    out = clean_model_answer(raw, {"[HIST: INC-125]"})
    assert out == (
        "Selon la documentation, AL-04 touche la capacité [2].\n\n[1]\n\n"
        "Historique : INC-125 [HIST: INC-125].\n  * détail indenté"
    )
    text, _ = _expand(out)
    assert "CITE_AS" not in text and "P07-TAB03-R11" not in text


def test_repeated_citations_are_collapsed() -> None:
    out, _ = _expand("AL-01 [1][1] puis [1] [1].")
    assert out == f"AL-01 {C1} puis {C1}."
