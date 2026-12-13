"""Section-based triplet dataset generator for cross-encoder fine-tuning.

Generates (query, positive, negative) triplets from any ingested corpus, with page-block
partitioning so no query leaks between train / validation / test.

By default the split is derived per corpus (`contiguous_page_splits`); curated presets can be
passed explicitly as `split_definitions`.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from typing import Any

from gridsight.domain.models import ElementType
from gridsight.storage.postgres import extract_technical_identifiers


@dataclass(frozen=True)
class Triplet:
    """A single (query, positive_passage, negative_passage) training example."""

    query: str
    positive: str
    negative: str
    positive_element_id: str
    negative_element_id: str
    positive_page: int
    negative_page: int
    generation_method: str


@dataclass
class TripletDataset:
    """Partitioned triplet dataset with metadata."""

    train: list[Triplet] = field(default_factory=list)
    val: list[Triplet] = field(default_factory=list)
    test: list[Triplet] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return len(self.train) + len(self.val) + len(self.test)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the dataset to a JSON-compatible dictionary."""

        def triplets_to_list(triplets: list[Triplet]) -> list[dict[str, Any]]:
            return [
                {
                    "query": t.query,
                    "positive": t.positive,
                    "negative": t.negative,
                    "positive_element_id": t.positive_element_id,
                    "negative_element_id": t.negative_element_id,
                    "positive_page": t.positive_page,
                    "negative_page": t.negative_page,
                    "generation_method": t.generation_method,
                }
                for t in triplets
            ]

        return {
            "train": triplets_to_list(self.train),
            "val": triplets_to_list(self.val),
            "test": triplets_to_list(self.test),
            "metadata": self.metadata,
        }

    def to_json(self) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)


# --- Section-Based Page Partitioning ---


def contiguous_page_splits(
    pages: set[int], train: float = 0.6, val: float = 0.15
) -> dict[str, set[int]]:
    """Generic split for any document: contiguous page blocks (no adjacent-section leakage).

    Pages are sorted and cut into train / val / test blocks of roughly 60 / 15 / 25 %, each
    split receiving at least one page when there are three pages or more.
    """
    ordered = sorted(pages)
    n = len(ordered)
    if n < 3:
        return {"train": set(ordered), "val": set(), "test": set()}
    n_train = max(1, round(n * train))
    n_val = max(1, round(n * val))
    n_train = min(n_train, n - 2)
    n_val = min(n_val, n - n_train - 1)
    return {
        "train": set(ordered[:n_train]),
        "val": set(ordered[n_train : n_train + n_val]),
        "test": set(ordered[n_train + n_val :]),
    }


def _page_to_split(
    page: int,
    split_definitions: dict[str, set[int]] | None = None,
) -> str:
    """Map a page number to its designated split."""
    mapping = split_definitions or {}
    for split_name, pages in mapping.items():
        if page in pages:
            return split_name
    return "train"  # Default fallback for unknown pages


# --- Query Templates ---

# French diagnostic query templates parameterized by content keywords
_QUERY_TEMPLATES_TEXT = [
    "Quelle est la procédure pour {keyword} ?",
    "Comment gérer {keyword} sur une installation PV ?",
    "Que faire en cas de {keyword} ?",
    "Quelles sont les étapes pour {keyword} ?",
    "Expliquer le fonctionnement de {keyword}.",
    "Décrivez la maintenance liée à {keyword}.",
]

_QUERY_TEMPLATES_TABLE = [
    "Quel est le code d'alarme associé à {keyword} ?",
    "Quels paramètres correspondent à {keyword} ?",
    "Quelle valeur correspond à {keyword} dans le tableau ?",
    "Identifier l'élément {keyword} dans les spécifications.",
]

_QUERY_TEMPLATES_CODE = [
    "Que signifie le code {code} ?",
    "Quelle action prendre pour l'alerte {code} ?",
    "Expliquer la signification de {code}.",
    "Donner les détails sur l'identifiant {code}.",
]


def _extract_keywords(text: str, max_keywords: int = 3) -> list[str]:
    """Extract meaningful keyword phrases from element text."""
    # Remove short noise words and extract meaningful fragments
    words = re.findall(r"[a-zàâäéèêëïîôùûüç]{4,}", text.lower())
    stopwords = {"dans", "avec", "pour", "plus", "sont", "être", "cette", "tout"}
    # Deduplicate preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for w in words:
        if w not in seen and w not in stopwords:
            seen.add(w)
            unique.append(w)
    return unique[:max_keywords]


def _extract_codes(text: str) -> list[str]:
    """Extract technical identifiers from text in deterministic order."""
    return extract_technical_identifiers(text)


def _generate_query(element: dict[str, Any], rng: random.Random) -> str | None:
    """Generate a French query targeting the given element."""
    content = element.get("content_text", "")
    if not content or len(content.strip()) < 20:
        return None

    el_type = element.get("element_type", "")

    # Try code-based queries first
    codes = _extract_codes(content)
    if codes:
        code = rng.choice(codes)
        template = rng.choice(_QUERY_TEMPLATES_CODE)
        return template.format(code=code)

    # Keyword-based queries
    keywords = _extract_keywords(content)
    if not keywords:
        return None

    keyword = rng.choice(keywords)
    if el_type == ElementType.TABLE_ROW:
        template = rng.choice(_QUERY_TEMPLATES_TABLE)
    else:
        template = rng.choice(_QUERY_TEMPLATES_TEXT)

    return template.format(keyword=keyword)


def _dedup_hash(query: str, pos_id: str, neg_id: str) -> str:
    """Compute a deterministic hash for deduplication."""
    key = f"{query}|{pos_id}|{neg_id}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


class TripletGenerator:
    """Generates section-partitioned training triplets from ingested document elements.

    Guarantees:
    - No query leakage: positive and negative are from the same split.
    - Deduplication by content hash.
    - Deterministic output given the same seed.
    """

    def __init__(
        self,
        seed: int = 42,
        split_definitions: dict[str, set[int]] | None = None,
    ) -> None:
        self.seed = seed
        # Seeded on purpose: reproducible training data, not a secret (B311/S311 reviewed).
        self.rng = random.Random(seed)  # noqa: S311  # nosec B311
        # None => derived per corpus by `generate` (contiguous page blocks).
        self.split_definitions: dict[str, set[int]] = split_definitions or {}

    def generate(
        self,
        elements: list[dict[str, Any]],
        triplets_per_element: int = 3,
        min_negative_distance: int = 0,
    ) -> TripletDataset:
        """Generate triplets from a list of element dictionaries.

        Args:
            elements: List of element dicts with keys: element_id, element_type,
                      page_number, content_text.
            triplets_per_element: Max triplets to generate per element.
            min_negative_distance: Minimum page distance for hard negatives (0 = any).

        Returns:
            TripletDataset with train/val/test splits.
        """
        # 1. Filter out elements with insufficient text
        valid_elements = [
            e for e in elements if e.get("content_text") and len(e["content_text"].strip()) >= 20
        ]

        # 2. Partition elements by split (generic contiguous split unless a preset was given)
        if not self.split_definitions:
            self.split_definitions = contiguous_page_splits(
                {int(e.get("page_number", 1)) for e in valid_elements}
            )
        split_elements: dict[str, list[dict[str, Any]]] = {
            "train": [],
            "val": [],
            "test": [],
        }
        for el in valid_elements:
            split_name = _page_to_split(el.get("page_number", 1), self.split_definitions)
            split_elements[split_name].append(el)

        # 3. Generate triplets within each split
        dataset = TripletDataset()
        seen_hashes: set[str] = set()

        for split_name, split_els in split_elements.items():
            if len(split_els) < 2:
                continue

            triplets = self._generate_split_triplets(
                split_els, triplets_per_element, min_negative_distance, seen_hashes
            )

            if split_name == "train":
                dataset.train = triplets
            elif split_name == "val":
                dataset.val = triplets
            else:
                dataset.test = triplets

        dataset.metadata = {
            "seed": self.seed,
            "total_elements": len(valid_elements),
            "split_counts": {k: len(v) for k, v in split_elements.items()},
            "triplet_counts": {
                "train": len(dataset.train),
                "val": len(dataset.val),
                "test": len(dataset.test),
                "total": dataset.total,
            },
            "generation_config": {
                "triplets_per_element": triplets_per_element,
                "min_negative_distance": min_negative_distance,
            },
            "partitioning": {
                "train_pages": sorted(self.split_definitions.get("train", set())),
                "val_pages": sorted(self.split_definitions.get("val", set())),
                "test_pages": sorted(self.split_definitions.get("test", set())),
            },
        }

        return dataset

    def _generate_split_triplets(
        self,
        elements: list[dict[str, Any]],
        max_per_element: int,
        min_neg_distance: int,
        seen: set[str],
    ) -> list[Triplet]:
        """Generate triplets within a single partition."""
        triplets: list[Triplet] = []

        for positive_el in elements:
            query = _generate_query(positive_el, self.rng)
            if query is None:
                continue

            # Find candidate negatives from same split
            pos_page = positive_el.get("page_number", 0)
            pos_id = positive_el.get("element_id", "")
            pos_text = positive_el.get("content_text", "")

            candidates = [
                e
                for e in elements
                if e.get("element_id") != pos_id
                and abs(e.get("page_number", 0) - pos_page) >= min_neg_distance
            ]

            if not candidates:
                continue

            # Sample negatives
            neg_count = min(max_per_element, len(candidates))
            sampled_negatives = self.rng.sample(candidates, neg_count)

            for neg_el in sampled_negatives:
                neg_id = neg_el.get("element_id", "")
                neg_text = neg_el.get("content_text", "")
                neg_page = neg_el.get("page_number", 0)

                dedup_key = _dedup_hash(query, pos_id, neg_id)
                if dedup_key in seen:
                    continue
                seen.add(dedup_key)

                # Determine generation method
                codes = _extract_codes(pos_text)
                method = "code_based" if codes else "keyword_based"

                triplets.append(
                    Triplet(
                        query=query,
                        positive=pos_text,
                        negative=neg_text,
                        positive_element_id=pos_id,
                        negative_element_id=neg_id,
                        positive_page=pos_page,
                        negative_page=neg_page,
                        generation_method=method,
                    )
                )

        return triplets
