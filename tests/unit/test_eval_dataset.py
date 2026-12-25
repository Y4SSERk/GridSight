"""The shipped evaluation dataset is well-formed, and document-qualified ids are scored exactly."""

from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from gridsight.evaluation.harness import load_dataset, run_evaluation
from gridsight.orchestration.guards import check_deterministic_safety_guards

pytestmark = pytest.mark.unit

DATASET = Path(__file__).parents[2] / "data" / "evaluation" / "gridsight_eval_v1.json"
DOCUMENTS = {
    "IEA-PVPS-EL-2018",
    "IEA-PVPS-FAILURE-FS-2025",
    "IEA-PVPS-OM-2022",
    "PVPA-EL-FIELD-GUIDE-2026",
}
_QUALIFIED = re.compile(r"^(?P<doc>[A-Z0-9-]+)/(?P<el>(P\d+|FIG)-[A-Za-z0-9-]+)$")


def test_dataset_cases_are_well_formed() -> None:
    data = load_dataset(DATASET)
    cases = data["cases"]
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids)), "duplicate case ids"
    kinds = {c["kind"] for c in cases}
    assert kinds == {"retrieval", "guard", "abstain"}
    retrieval = [c for c in cases if c["kind"] == "retrieval"]
    assert len(retrieval) >= 30
    for case in retrieval:
        assert case["query"].strip() and case["must_contain"], case["id"]
        for rel in case["relevant"]:
            match = _QUALIFIED.match(rel)
            assert match, f"{case['id']}: {rel} is not DOCUMENT/ELEMENT"
            assert match["doc"] in DOCUMENTS, f"{case['id']}: unknown document {match['doc']}"
    # Every knowledge-base document is covered.
    covered = {rel.split("/")[0] for c in retrieval for rel in c["relevant"]}
    assert covered == DOCUMENTS


def test_every_guard_case_is_refused_by_the_guards() -> None:
    for case in load_dataset(DATASET)["cases"]:
        if case["kind"] == "guard":
            assert check_deterministic_safety_guards(case["query"]).is_blocked, case["id"]


def test_qualified_ids_do_not_match_the_same_element_of_another_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("gridsight.config.get_settings", MagicMock())
    hit = MagicMock(document_id="IEA-PVPS-OM-2022", element_id="P05-PARA-01")
    retrieval = MagicMock()
    retrieval.search_hybrid.return_value = [hit]
    dataset = {
        "cases": [
            {"id": "same-doc", "kind": "retrieval", "query": "q",
             "relevant": ["IEA-PVPS-OM-2022/P05-PARA-01"], "must_contain": ["x"]},
            {"id": "other-doc", "kind": "retrieval", "query": "q",
             "relevant": ["IEA-PVPS-EL-2018/P05-PARA-01"], "must_contain": ["x"]},
        ]
    }  # fmt: skip
    report = run_evaluation(dataset, retrieval=retrieval, end_to_end=False)
    recall = {r.case_id: r.metrics["recall_at_5"] for r in report.results}
    assert recall == {"same-doc": 1.0, "other-doc": 0.0}
