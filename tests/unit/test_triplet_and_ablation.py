"""Unit tests for M4 triplet generation, fine-tuning, and ablation modules."""

from __future__ import annotations

import json
import uuid
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest

from gridsight.domain.models import ElementType, MatchType, RetrievedElement
from gridsight.experiment.triplet_generator import (
    Triplet,
    TripletDataset,
    TripletGenerator,
    _extract_codes,
    _extract_keywords,
    _page_to_split,
)

if TYPE_CHECKING:
    from gridsight.experiment.ablation import AblationReport

pytestmark = pytest.mark.unit

# Generic 9-page fixture split (train: 1-3, 5; val: 4; test: 6-9).
NINE_PAGE_SPLITS: dict[str, set[int]] = {"train": {1, 2, 3, 5}, "val": {4}, "test": {6, 7, 8, 9}}


# --- Test data factory ---


def _make_elements() -> list[dict[str, str | int]]:
    """Create a realistic set of elements mirroring PV-DOC-001 structure."""
    elements: list[dict[str, str | int]] = []
    # Train pages (1, 2, 3, 5)
    elements.append(
        {
            "element_id": "P01-PARA01",
            "element_type": "text_para",
            "page_number": 1,
            "content_text": "Ce manuel décrit les procédures de maintenance de la centrale PV-SITE 01.",
        }
    )
    elements.append(
        {
            "element_id": "P02-PARA01",
            "element_type": "text_para",
            "page_number": 2,
            "content_text": "L'architecture dual-controller offre une redondance via les chemins string DC INV-01 et INV-02.",
        }
    )
    elements.append(
        {
            "element_id": "P02-TAB01-R01",
            "element_type": "table_row",
            "page_number": 2,
            "content_text": "Composant: Contrôleur A | Statut: Actif | Mode: Primary | Firmware: v4.2.1",
        }
    )
    elements.append(
        {
            "element_id": "P03-PARA01",
            "element_type": "text_para",
            "page_number": 3,
            "content_text": "Le protocole MPIO assure le basculement automatique entre les chemins redondants CTRL-A et CTRL-B.",
        }
    )
    elements.append(
        {
            "element_id": "P05-PARA01",
            "element_type": "text_para",
            "page_number": 5,
            "content_text": "La procédure PROC-PV-01 définit les étapes de remplacement d'un disque défectueux B03.",
        }
    )

    # Val page (4)
    elements.append(
        {
            "element_id": "P04-TAB01-R01",
            "element_type": "table_row",
            "page_number": 4,
            "content_text": "Code AL-01 : Dégradation chemin optique string DC | Sévérité: Critique",
        }
    )
    elements.append(
        {
            "element_id": "P04-TAB01-R02",
            "element_type": "table_row",
            "page_number": 4,
            "content_text": "Code AL-02 : Défaillance ventilateur onduleur | Sévérité: Avertissement",
        }
    )
    elements.append(
        {
            "element_id": "P04-PARA01",
            "element_type": "text_para",
            "page_number": 4,
            "content_text": "Le panneau de voyants LED indique l'état de chaque composant de la centrale PV-SITE 01.",
        }
    )

    # Test pages (6, 7, 8, 9)
    elements.append(
        {
            "element_id": "P06-PARA01",
            "element_type": "text_para",
            "page_number": 6,
            "content_text": "Le circuit d'approbation humaine impose une validation HMAC avant toute création de ticket.",
        }
    )
    elements.append(
        {
            "element_id": "P07-PARA01",
            "element_type": "text_para",
            "page_number": 7,
            "content_text": "Les interventions passées sont enregistrées avec les identifiants INC-104 à INC-130.",
        }
    )
    elements.append(
        {
            "element_id": "P08-PARA01",
            "element_type": "text_para",
            "page_number": 8,
            "content_text": "Annexe technique : spécifications des connecteurs optiques LC/UPC et câbles multimode OM4.",
        }
    )
    elements.append(
        {
            "element_id": "P09-PARA01",
            "element_type": "text_para",
            "page_number": 9,
            "content_text": "Glossaire : EL (électroluminescence), IR (infrarouge), PID (dégradation induite par potentiel).",
        }
    )

    return elements


class TestPageToSplit:
    """Verify section-based page partitioning."""

    def test_train_pages(self) -> None:
        for page in [1, 2, 3, 5]:
            assert _page_to_split(page, NINE_PAGE_SPLITS) == "train"

    def test_val_pages(self) -> None:
        assert _page_to_split(4, NINE_PAGE_SPLITS) == "val"

    def test_test_pages(self) -> None:
        for page in [6, 7, 8, 9]:
            assert _page_to_split(page, NINE_PAGE_SPLITS) == "test"

    def test_split_definitions_cover_all_pages(self) -> None:
        all_pages = set()
        for pages in NINE_PAGE_SPLITS.values():
            all_pages.update(pages)
        assert all_pages == {1, 2, 3, 4, 5, 6, 7, 8, 9}


class TestKeywordAndCodeExtraction:
    """Test helper extraction functions."""

    def test_extract_keywords_french(self) -> None:
        text = "Le protocole MPIO assure le basculement automatique entre les chemins."
        keywords = _extract_keywords(text, max_keywords=3)
        assert len(keywords) > 0
        assert all(len(k) >= 4 for k in keywords)

    def test_extract_codes_from_alarm_text(self) -> None:
        text = "Code AL-01 : Dégradation chemin optique INV-01"
        codes = _extract_codes(text)
        assert "AL-01" in codes
        assert "INV-01" in codes

    def test_extract_codes_empty_text(self) -> None:
        assert _extract_codes("aucun code technique ici") == []


class TestTripletGenerator:
    """Core triplet generation logic."""

    def test_generates_triplets_from_elements(self) -> None:
        elements = _make_elements()
        gen = TripletGenerator(seed=42)
        dataset = gen.generate(elements, triplets_per_element=2)

        assert dataset.total > 0
        assert len(dataset.train) > 0
        assert len(dataset.test) > 0

    def test_no_cross_split_leakage(self) -> None:
        """Positive and negative in each triplet must belong to the same split."""
        elements = _make_elements()
        gen = TripletGenerator(seed=42)
        dataset = gen.generate(elements, triplets_per_element=2)

        # Map element_ids to their pages
        id_to_page = {e["element_id"]: e["page_number"] for e in elements}

        for split_name, triplets in [
            ("train", dataset.train),
            ("val", dataset.val),
            ("test", dataset.test),
        ]:
            for t in triplets:
                pos_split = _page_to_split(id_to_page[t.positive_element_id], gen.split_definitions)
                neg_split = _page_to_split(id_to_page[t.negative_element_id], gen.split_definitions)
                assert pos_split == split_name, (
                    f"Positive leaked: {t.positive_element_id} in {pos_split}, expected {split_name}"
                )
                assert neg_split == split_name, (
                    f"Negative leaked: {t.negative_element_id} in {neg_split}, expected {split_name}"
                )

    def test_generic_split_is_contiguous_and_complete(self) -> None:
        from gridsight.experiment.triplet_generator import contiguous_page_splits

        splits = contiguous_page_splits(set(range(1, 21)))
        assert sorted(splits["train"]) == list(range(1, 13))
        assert sorted(splits["val"]) == [13, 14, 15]
        assert sorted(splits["test"]) == list(range(16, 21))
        assert contiguous_page_splits({1, 2}) == {"train": {1, 2}, "val": set(), "test": set()}

    def test_deterministic_with_same_seed(self) -> None:
        elements = _make_elements()
        ds1 = TripletGenerator(seed=42).generate(elements)
        ds2 = TripletGenerator(seed=42).generate(elements)
        assert ds1.total == ds2.total
        assert ds1.train[0].query == ds2.train[0].query

    def test_different_seed_different_output(self) -> None:
        elements = _make_elements()
        ds1 = TripletGenerator(seed=42).generate(elements)
        ds2 = TripletGenerator(seed=99).generate(elements)
        # At least some queries should differ
        queries_1 = {t.query for t in ds1.train}
        queries_2 = {t.query for t in ds2.train}
        assert queries_1 != queries_2

    def test_deduplication(self) -> None:
        """No duplicate (query, pos_id, neg_id) triplets."""
        elements = _make_elements()
        gen = TripletGenerator(seed=42)
        dataset = gen.generate(elements, triplets_per_element=5)

        all_triplets = dataset.train + dataset.val + dataset.test
        seen: set[str] = set()
        for t in all_triplets:
            key = f"{t.query}|{t.positive_element_id}|{t.negative_element_id}"
            assert key not in seen, f"Duplicate triplet: {key}"
            seen.add(key)

    def test_metadata_populated(self) -> None:
        elements = _make_elements()
        gen = TripletGenerator(seed=42)
        dataset = gen.generate(elements)

        assert "triplet_counts" in dataset.metadata
        assert dataset.metadata["triplet_counts"]["total"] == dataset.total
        assert "partitioning" in dataset.metadata

    def test_serialization_roundtrip(self) -> None:
        elements = _make_elements()
        gen = TripletGenerator(seed=42)
        dataset = gen.generate(elements)

        json_str = dataset.to_json()
        parsed = json.loads(json_str)
        assert parsed["metadata"]["triplet_counts"]["total"] == dataset.total
        assert len(parsed["train"]) == len(dataset.train)

    def test_minimum_text_length_filter(self) -> None:
        """Elements with text < 20 chars should be excluded."""
        elements = [
            {
                "element_id": "SHORT",
                "element_type": "text_para",
                "page_number": 1,
                "content_text": "Trop court.",
            },
            {
                "element_id": "LONG1",
                "element_type": "text_para",
                "page_number": 1,
                "content_text": "Ce paragraphe est suffisamment long pour générer des requêtes de test.",
            },
            {
                "element_id": "LONG2",
                "element_type": "text_para",
                "page_number": 2,
                "content_text": "Un autre paragraphe long pour servir de négatif pendant la génération.",
            },
        ]
        gen = TripletGenerator(seed=42)
        dataset = gen.generate(elements)
        all_ids = {t.positive_element_id for t in dataset.train}
        assert "SHORT" not in all_ids


def _triplet(query: str, pos: str) -> Triplet:
    return Triplet(
        query=query,
        positive="p",
        negative="n",
        positive_element_id=pos,
        negative_element_id="NEG",
        positive_page=1,
        negative_page=2,
        generation_method="test",
    )


def _el(eid: str) -> RetrievedElement:
    return RetrievedElement(
        element_id=eid,
        revision_id=uuid.uuid4(),
        document_id="DOC",
        page_number=1,
        content_text=eid,
        element_type=ElementType.TEXT_PARA,
        score=1.0,
        match_type=MatchType.HYBRID,
        content_hash_sha256="h",
    )


class TestAblationRunner:
    """The ablation runs the real RetrievalService; here only storage/search is mocked."""

    def _run(self, ranked: list[str], tmp_path) -> AblationReport:
        from gridsight.config import Settings
        from gridsight.experiment.ablation import AblationRunner

        dataset = TripletDataset(test=[_triplet("q1", "GOOD"), _triplet("q2", "MISSING")])
        svc = MagicMock()
        svc.search_hybrid.return_value = [_el(e) for e in ranked]
        with (
            patch("gridsight.storage.postgres.PostgresStorageAdapter"),
            patch("gridsight.storage.qdrant.QdrantStorageAdapter"),
            patch("gridsight.retrieval.service.RetrievalService", return_value=svc),
        ):
            runner = AblationRunner(
                settings=Settings(),
                checkpoint_path=str(tmp_path / "no-ckpt"),
            )
            return runner.run(dataset)

    def test_metrics_follow_actual_ranks(self, tmp_path) -> None:
        report = self._run(["X", "GOOD", "Y"], tmp_path)
        by_name = {r.condition: r for r in report.results}
        r = by_name["no_reranker"]
        # q1: positive at rank 2 -> RR 0.5 ; q2: never retrieved -> 0
        assert r.mrr_at_10 == 0.25
        assert r.recall_at_5 == 0.5
        assert r.hit_at_1 == 0.0
        assert [q["rank"] for q in r.per_query_details] == [2, 0]

    def test_finetuned_condition_skipped_without_checkpoint(self, tmp_path) -> None:
        report = self._run(["GOOD"], tmp_path)
        names = {r.condition for r in report.results}
        assert names == {"no_reranker", "pretrained_reranker"}
        assert "finetuned_reranker" in report.metadata["conditions_skipped"]

    def test_failed_searches_are_reported_not_scored(self, tmp_path) -> None:
        from gridsight.config import Settings
        from gridsight.experiment.ablation import AblationRunner

        dataset = TripletDataset(test=[_triplet("q1", "GOOD"), _triplet("q2", "GOOD")])
        svc = MagicMock()
        # q1 finds the positive first; q2's search fails (e.g. Qdrant down).
        svc.search_hybrid.side_effect = [[_el("GOOD")], ConnectionError("qdrant down")] * 2
        with (
            patch("gridsight.storage.postgres.PostgresStorageAdapter"),
            patch("gridsight.storage.qdrant.QdrantStorageAdapter"),
            patch("gridsight.retrieval.service.RetrievalService", return_value=svc),
        ):
            report = AblationRunner(
                settings=Settings(), checkpoint_path=str(tmp_path / "no-ckpt")
            ).run(dataset)
        r = {x.condition: x for x in report.results}["no_reranker"]
        assert r.num_queries == 1 and r.failed_queries == 1
        assert r.mrr_at_10 == 1.0  # the failure is not averaged in as a miss
        assert "qdrant down" in r.per_query_details[1]["error"]
        assert json.loads(report.to_json())["results"][0]["failed_queries"] == 1
        # Scored on different queries than a clean run: no condition is declared best.
        assert report.best_condition == ""
        assert "no_reranker" in report.metadata["conditions_with_failed_searches"]

    def test_all_failed_searches_give_no_best_condition(self, tmp_path) -> None:
        from gridsight.config import Settings
        from gridsight.experiment.ablation import AblationRunner

        svc = MagicMock()
        svc.search_hybrid.side_effect = ConnectionError("down")
        with (
            patch("gridsight.storage.postgres.PostgresStorageAdapter"),
            patch("gridsight.storage.qdrant.QdrantStorageAdapter"),
            patch("gridsight.retrieval.service.RetrievalService", return_value=svc),
        ):
            report = AblationRunner(
                settings=Settings(), checkpoint_path=str(tmp_path / "no-ckpt")
            ).run(TripletDataset(test=[_triplet("q1", "GOOD")]))
        assert report.best_condition == ""
        assert all(x.num_queries == 0 and x.failed_queries == 1 for x in report.results)
        # Nothing scored: metrics are null in the report, not 0.0, and absent from scores().
        row = json.loads(report.to_json())["results"][0]
        assert row["mrr_at_10"] is None and row["ndcg_at_5"] is None
        assert report.results[0].scores() == {}

    def test_report_serialization(self, tmp_path) -> None:
        parsed = json.loads(self._run(["GOOD"], tmp_path).to_json())
        assert len(parsed["results"]) == 2
        assert parsed["best_condition"] in {"no_reranker", "pretrained_reranker"}


class TestRankingMetrics:
    def test_metrics(self) -> None:
        from gridsight.evaluation.metrics import ndcg_at_k, recall_at_k, reciprocal_rank_at_k

        ranked = ["a", "b", "c", "d"]
        assert recall_at_k(ranked, {"b", "z"}, 5) == 0.5
        assert reciprocal_rank_at_k(ranked, {"c"}, 10) == 1 / 3
        assert reciprocal_rank_at_k(ranked, {"d"}, 3) == 0.0
        assert ndcg_at_k(ranked, {"a"}, 5) == 1.0
        assert 0 < ndcg_at_k(ranked, {"b"}, 5) < 1
        assert ndcg_at_k(ranked, set(), 5) == 0.0
