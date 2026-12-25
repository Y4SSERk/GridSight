"""Hybrid retrieval: PostgreSQL authority, model-identity check, parallel channels, revalidation.

Per query, the set of active revisions visible to the caller is resolved ONCE from
PostgreSQL (`RetrievalScope`); every channel searches exactly that scope, so a concurrent
revision switch cannot mix revisions inside one answer.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING

from gridsight.config import Settings, get_settings
from gridsight.domain.models import EmbeddingModelMismatchError, RetrievedElement
from gridsight.inference import raise_if_cancelled
from gridsight.ingestion.embedder import EmbeddingService, get_embedding_service
from gridsight.observability import timed
from gridsight.retrieval.citation import (
    CitationReport,
    CitationVerifier,
    format_untrusted_context,
)
from gridsight.retrieval.fusion import reciprocal_rank_fusion
from gridsight.retrieval.reranker import RerankerService, get_reranker_service
from gridsight.storage.postgres import PostgresStorageAdapter, extract_technical_identifiers
from gridsight.storage.qdrant import QdrantStorageAdapter
from gridsight.text_utils import content_terms, strip_accents

if TYPE_CHECKING:
    from collections.abc import Callable
    from uuid import UUID

# Channel weights for Reciprocal Rank Fusion.
W_LEXICAL, W_DENSE, W_EXACT, W_TEXT_VISUAL, W_IMAGE = 1.0, 1.0, 1.5, 0.8, 1.2
RRF_K = 60
# Figures offered as possible matches for the photos of a question, shared between them. Among
# the fact-sheet photos, the closest other photo shows the same defect 1 time in 3 only.
PHOTO_CANDIDATES = 3

_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="retrieval")


def _distinct_captions(figures: list[RetrievedElement]) -> list[RetrievedElement]:
    """The first figure of each caption: photos of one row share it and add no other lead."""
    first: dict[str, RetrievedElement] = {}
    for el in figures:
        first.setdefault(el.content_text.split(": ", 1)[-1], el)
    return list(first.values())


@dataclass(frozen=True)
class RetrievalScope:
    """Active revisions (resolved once from PostgreSQL) that a query may read."""

    revision_ids: list[UUID]
    labels: dict[UUID, str] = field(default_factory=dict)  # revision_id -> revision label

    @property
    def is_empty(self) -> bool:
        return not self.revision_ids


class RetrievalService:
    """Coordinates hybrid retrieval queries, model-identity checks, and evidence revalidation."""

    def __init__(
        self,
        settings: Settings | None = None,
        postgres: PostgresStorageAdapter | None = None,
        qdrant: QdrantStorageAdapter | None = None,
        embedder: EmbeddingService | None = None,
        reranker: RerankerService | None = None,
        citation_verifier: CitationVerifier | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.postgres = postgres or PostgresStorageAdapter(self.settings)
        self.qdrant = qdrant or QdrantStorageAdapter(self.settings)
        self.embedder = embedder or get_embedding_service(self.settings)
        self.reranker = reranker or get_reranker_service(settings=self.settings)
        self.citation_verifier = citation_verifier or CitationVerifier(postgres=self.postgres)

    # ------------------------------------------------------------------ scope

    def resolve_scope(
        self,
        access_groups: list[str] | None = None,
        document_ids: list[str] | None = None,
    ) -> RetrievalScope:
        """Resolve the active revisions readable by `access_groups` in a single query.

        Raises EmbeddingModelMismatchError if a revision was embedded by other models than the
        query embedder (vectors would be incomparable).
        """
        revs = self.postgres.get_active_revisions(document_ids, access_groups)
        current = self.embedder.model_id
        for rev_id, info in revs.items():
            ingested = info.get("embedding_model")
            if ingested != current:
                raise EmbeddingModelMismatchError(
                    f"Embedding model mismatch: the query embedder ({current}) did not embed "
                    f"revision {rev_id} ({info['document_id']}, embedded by {ingested}). "
                    "Re-ingest it with the configured models."
                )
        return RetrievalScope(
            revision_ids=list(revs),
            labels={k: str(v["revision"]) for k, v in revs.items()},
        )

    # ------------------------------------------------------------------ hybrid

    def search_hybrid(
        self,
        query: str,
        document_id: str | None = None,
        access_groups: list[str] | None = None,
        limit_per_channel: int = 10,
        top_k_rerank: int = 3,
        include_visual: bool = False,
        query_images: list[bytes] | None = None,
        document_ids: list[str] | None = None,
        scope: RetrievalScope | None = None,
        judge_query: str | None = None,
    ) -> list[RetrievedElement]:
        """End-to-end hybrid multimodal retrieval.

        `judge_query`: the question relevance is judged against (rerank, grounding, floor) when
        `query` is only a relaxed form of it used to find candidates. A keyword-only retry
        ("australia capital") matches an off-topic passage far better than the question asked,
        so judging it would let out-of-domain questions through.

        1. Fail closed on empty access groups or empty text+images.
        2. Resolve the scope (active revisions visible to the caller) once.
        3. Run channels in parallel: lexical FTS, dense text, exact codes, text->figure,
           image->figure.
        4. Weighted Reciprocal Rank Fusion (k=60).
        5. Revalidate fused candidates against PostgreSQL in one query.
        6. Cross-encoder rerank (text) or keep RRF order (image-only); abstain when a
           text-only query has no lexical/code grounding signal.
        """
        has_text = bool(query and query.strip())
        images = [img for img in (query_images or []) if isinstance(img, bytes) and img]
        if not access_groups or (not has_text and not images):
            return []

        docs = document_ids or ([document_id] if document_id else None)
        sc = scope or self.resolve_scope(access_groups, docs)
        if sc.is_empty:
            return []

        fused, exact, matches = self._fuse(
            query, images, include_visual, sc, access_groups, limit_per_channel
        )
        if not fused:
            return []

        if not has_text:
            return self._photo_matches_first(matches, fused, top_k_rerank)

        raise_if_cancelled()  # the rerank is the slow step: skip it for a stopped request
        with timed("rerank"):
            judged = judge_query or query
            reranked = self.reranker.rerank(query=judged, candidates=fused, top_k=top_k_rerank)
        if images:
            reranked = self._photo_matches_first(matches, reranked, top_k_rerank)

        if not images and not exact and not self._has_grounding(judged, reranked):
            return []  # abstain: evidence shares no code and too few query terms
        if not images and not exact and self._below_relevance_floor(reranked):
            return []  # abstain: even the best passage is judged irrelevant by the reranker
        return reranked

    @staticmethod
    def _photo_matches_first(
        matches: list[RetrievedElement], elements: list[RetrievedElement], limit: int
    ) -> list[RetrievedElement]:
        """Lead with the figures closest to the photos, marked as such.

        The text rerank cannot judge them: for "What is this defect?" it ranked the very figure
        the photo shows last, and the answer said that nothing matched.
        """
        scored = {(el.revision_id, el.element_id): el for el in elements}
        first = {}
        for el in matches:
            key = (el.revision_id, el.element_id)
            first[key] = scored.get(key, el).model_copy(update={"photo_match": True})
        rest = [el for key, el in scored.items() if key not in first]
        return [*first.values(), *rest][:limit]

    def fused_candidates(
        self,
        query: str,
        access_groups: list[str],
        scope: RetrievalScope,
        limit_per_channel: int = 10,
    ) -> list[RetrievedElement]:
        """The text candidates the reranker would receive, in RRF order (no rerank, no abstain).

        Used to mine training negatives from exactly the shortlist the reranker sees.
        """
        if not access_groups or not query.strip() or scope.is_empty:
            return []
        fused, _, _ = self._fuse(query, [], False, scope, access_groups, limit_per_channel)
        return fused

    def _fuse(
        self,
        query: str,
        images: list[bytes],
        include_visual: bool,
        sc: RetrievalScope,
        access_groups: list[str],
        limit_per_channel: int,
    ) -> tuple[list[RetrievedElement], list[RetrievedElement], list[RetrievedElement]]:
        """Embed, search every channel, fuse (RRF) and revalidate.

        Returns (fused, exact hits, the figures most similar to the photos).
        """
        has_text = bool(query and query.strip())
        n = limit_per_channel
        groups = access_groups
        revs = sc.revision_ids
        # 1) Model inference runs sequentially in THIS thread: torch models are neither
        #    thread-safe to lazily load nor faster when run concurrently on CPU.
        with timed("embed"):
            text_vec = self.embedder.embed_text([query])[0] if has_text else None
            text_visual_vec = (
                self.embedder.embed_text_for_visual([query])[0]
                if has_text and include_visual
                else None
            )
            image_vecs = self.embedder.embed_image(images) if images else []

        # 2) Only I/O-bound searches (PostgreSQL, Qdrant) run in parallel.
        jobs: list[tuple[float, Callable[[], list[RetrievedElement]]]] = []
        if has_text:
            jobs += [
                (W_LEXICAL, lambda: self.postgres.search_lexical(query, revs, groups, n)),
                (W_DENSE, lambda: self.qdrant.search_text(text_vec or [], revs, groups, n)),
                (
                    W_EXACT,
                    lambda: self.postgres.search_exact_identifiers(
                        extract_technical_identifiers(query), revs, groups, n
                    ),
                ),
            ]
            if text_visual_vec is not None:
                jobs.append(
                    (
                        W_TEXT_VISUAL,
                        lambda: self.qdrant.search_visual(text_visual_vec, revs, groups, 3, True),
                    )
                )
        jobs += [
            (W_IMAGE, partial(self.qdrant.search_visual, vec, revs, groups, n, True))
            for vec in image_vecs
        ]

        with timed("search"):
            futures = [(w, _EXECUTOR.submit(fn)) for w, fn in jobs]
            channels = [(w, f.result()) for w, f in futures]
            exact = channels[2][1] if has_text else []
            non_empty = [(w, c) for w, c in channels if c]
            if not non_empty:
                return [], exact, []

            fused = reciprocal_rank_fusion(
                ranked_lists=[c for _, c in non_empty],
                weights=[w for w, _ in non_empty],
                k=RRF_K,
                limit=self._rerank_candidates(n),
            )
            fused = self.postgres.revalidate_elements(fused, sc.revision_ids, access_groups)
            per_photo = max(1, PHOTO_CANDIDATES // max(1, len(image_vecs)))
            closest = [
                el
                for _, found in channels[len(channels) - len(image_vecs) :]
                for el in _distinct_captions(found)[:per_photo]
            ]
            if closest:
                closest = self.postgres.revalidate_elements(closest, sc.revision_ids, access_groups)
        return fused, exact, closest

    def _rerank_candidates(self, per_channel: int) -> int:
        """Fused candidates passed to the cross-encoder: its cost grows linearly with them."""
        cap = self.settings.rerank_max_candidates
        return min(per_channel * 2, cap) if cap > 0 else per_channel * 2

    def _below_relevance_floor(self, elements: list[RetrievedElement]) -> bool:
        """True when a calibrated reranker scores every passage under RETRIEVAL_MIN_RELEVANCE.

        Term overlap alone lets "What is the capital of Australia?" through on a bibliography
        line naming an Australian university; the cross-encoder scores such passages far lower
        than any passage that answers a maintenance question.
        """
        floor = self.settings.retrieval_min_relevance
        if floor <= 0 or getattr(self.reranker, "calibrated", False) is not True or not elements:
            return False
        return max(e.score for e in elements) < floor

    @staticmethod
    def _has_grounding(query: str, elements: list[RetrievedElement]) -> bool:
        """True if one element contains a query code, or most of the query's content terms.

        With OR-semantics lexical search, a single generic word can match; requiring term
        coverage (half of the terms, at least one) keeps out-of-domain questions from being
        "answered".
        """
        codes = set(extract_technical_identifiers(query))
        terms = content_terms(query)
        needed = max(1, len(terms) // 2)
        for el in elements:
            upper = el.content_text.upper()
            if any(c in upper for c in codes):
                return True
            norm = strip_accents(el.content_text.lower())
            if terms and sum(t[:5] in norm for t in terms) >= needed:
                return True
        return False

    # ------------------------------------------------------------------ context & citations

    def format_context(
        self, elements: list[RetrievedElement], scope: RetrievalScope | None = None
    ) -> str:
        """Format elements into [UNTRUSTED_DOCUMENT_DATA] context with per-revision labels."""
        return format_untrusted_context(
            elements, revision_label=self.revision_labels(elements, scope)
        )

    def revision_labels(
        self, elements: list[RetrievedElement], scope: RetrievalScope | None = None
    ) -> dict[UUID, str]:
        """revision_id -> revision label for these elements (from the scope when available)."""
        if scope is None and elements:
            revs = self.postgres.get_active_revisions(list({e.document_id for e in elements}))
            return {k: str(v["revision"]) for k, v in revs.items()}
        return scope.labels if scope else {}

    def verify_citations(
        self,
        text: str,
        document_id: str | None = None,
        scope: RetrievalScope | None = None,
    ) -> CitationReport:
        """Verify citations in text against the active revisions in PostgreSQL."""
        rev_ids = scope.revision_ids if scope else None
        return self.citation_verifier.verify_citations(
            text=text, document_id=document_id, active_revision_ids=rev_ids
        )
