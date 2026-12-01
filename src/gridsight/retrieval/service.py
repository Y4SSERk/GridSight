"""Hybrid retrieval: PostgreSQL authority, model-identity check, parallel channels, revalidation.

Per query, the set of active revisions visible to the caller is resolved ONCE from
PostgreSQL (`RetrievalScope`); every channel searches exactly that scope, so a concurrent
revision switch cannot mix revisions inside one answer.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from uuid import UUID

from gridsight.config import Settings, get_settings
from gridsight.domain.models import EmbeddingModelMismatchError, RetrievedElement
from gridsight.inference import raise_if_cancelled
from gridsight.ingestion.embedder import EmbeddingService, get_embedding_service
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

# Channel weights for Reciprocal Rank Fusion.
W_LEXICAL, W_DENSE, W_EXACT, W_TEXT_VISUAL, W_IMAGE = 1.0, 1.0, 1.5, 0.8, 1.2
RRF_K = 60

_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="retrieval")


@dataclass(frozen=True)
class RetrievalScope:
    """Active revisions (resolved once from PostgreSQL) that a query may read."""

    revision_ids: list[UUID]
    labels: dict[UUID, str] = field(default_factory=dict)  # revision_id -> revision label
    documents: dict[UUID, str] = field(default_factory=dict)  # revision_id -> document_id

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
        check_models: bool = True,
    ) -> RetrievalScope:
        """Resolve the active revisions readable by `access_groups` in a single query.

        Raises EmbeddingModelMismatchError if a revision was embedded by other models than the
        query embedder (vectors would be incomparable).
        """
        revs = self.postgres.get_active_revisions(document_ids, access_groups)
        if check_models:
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
            documents={k: str(v["document_id"]) for k, v in revs.items()},
        )

    def resolve_active_revision_id(self, document_id: str) -> UUID:
        """Resolve the authoritative active revision UUID of one document."""
        active_rev = self.postgres.get_active_revision(document_id)
        if not active_rev or not active_rev.get("id"):
            raise ValueError(f"Document '{document_id}' has no active revision in PostgreSQL.")
        return UUID(str(active_rev["id"]))

    def _scope(
        self,
        scope: RetrievalScope | None,
        document_id: str | None,
        access_groups: list[str] | None,
    ) -> RetrievalScope:
        if scope is not None:
            return scope
        return self.resolve_scope(access_groups, [document_id] if document_id else None)

    # ------------------------------------------------------------------ channels

    def search_lexical(
        self,
        query: str,
        document_id: str | None = None,
        access_groups: list[str] | None = None,
        limit: int = 10,
        scope: RetrievalScope | None = None,
    ) -> list[RetrievedElement]:
        """French full-text search against active elements in PostgreSQL."""
        if not access_groups or not query.strip():
            return []
        sc = self._scope(scope, document_id, access_groups)
        return self.postgres.search_lexical(query, sc.revision_ids, access_groups, limit)

    def search_exact_identifiers(
        self,
        query_or_codes: str | list[str],
        document_id: str | None = None,
        access_groups: list[str] | None = None,
        limit: int = 10,
        scope: RetrievalScope | None = None,
    ) -> list[RetrievedElement]:
        """Exact technical identifier matching (e.g. INV-01, STR-12, INC-104)."""
        if not access_groups:
            return []
        codes = (
            extract_technical_identifiers(query_or_codes)
            if isinstance(query_or_codes, str)
            else [c.strip().upper() for c in query_or_codes if c.strip()]
        )
        if not codes:
            return []
        sc = self._scope(scope, document_id, access_groups)
        return self.postgres.search_exact_identifiers(codes, sc.revision_ids, access_groups, limit)

    def search_dense_text(
        self,
        query: str,
        document_id: str | None = None,
        access_groups: list[str] | None = None,
        limit: int = 10,
        scope: RetrievalScope | None = None,
    ) -> list[RetrievedElement]:
        """Dense text search in Qdrant (revalidated against PostgreSQL when called directly)."""
        if not access_groups or not query.strip():
            return []
        sc = self._scope(scope, document_id, access_groups)
        if sc.is_empty:
            return []
        vector = self.embedder.embed_text([query])[0]
        hits = self.qdrant.search_text(vector, sc.revision_ids, access_groups, limit)
        if scope is not None:  # inside search_hybrid: revalidated once after fusion
            return hits
        return self.postgres.revalidate_elements(hits, sc.revision_ids, access_groups)

    def search_visual(
        self,
        query_or_image: str | bytes,
        document_id: str | None = None,
        access_groups: list[str] | None = None,
        limit: int = 5,
        is_technical_only: bool = True,
        scope: RetrievalScope | None = None,
    ) -> list[RetrievedElement]:
        """Text-to-figure or photo-to-figure search in Qdrant visual_elements."""
        if not access_groups or not query_or_image:
            return []
        if isinstance(query_or_image, str) and not query_or_image.strip():
            return []
        sc = self._scope(scope, document_id, access_groups)
        if sc.is_empty:
            return []
        vector = (
            self.embedder.embed_text_for_visual([query_or_image])[0]
            if isinstance(query_or_image, str)
            else self.embedder.embed_image([query_or_image])[0]
        )
        hits = self.qdrant.search_visual(
            vector, sc.revision_ids, access_groups, limit, is_technical_only
        )
        if scope is not None:
            return hits
        return self.postgres.revalidate_elements(hits, sc.revision_ids, access_groups)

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
    ) -> list[RetrievedElement]:
        """End-to-end hybrid multimodal retrieval.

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

        n = limit_per_channel
        groups = access_groups
        revs = sc.revision_ids
        # 1) Model inference runs sequentially in THIS thread: torch models are neither
        #    thread-safe to lazily load nor faster when run concurrently on CPU.
        text_vec = self.embedder.embed_text([query])[0] if has_text else None
        text_visual_vec = (
            self.embedder.embed_text_for_visual([query])[0] if has_text and include_visual else None
        )
        image_vecs = self.embedder.embed_image(images) if images else []

        # 2) Only I/O-bound searches (PostgreSQL, Qdrant) run in parallel.
        jobs: list[tuple[float, Callable[[], list[RetrievedElement]]]] = []
        if has_text:
            jobs += [
                (W_LEXICAL, lambda: self.postgres.search_lexical(query, revs, groups, n)),
                (W_DENSE, lambda: self.qdrant.search_text(text_vec or [], revs, groups, n)),
                (W_EXACT, lambda: self.search_exact_identifiers(query, None, groups, n, sc)),
            ]
            if text_visual_vec is not None:
                jobs.append(
                    (
                        W_TEXT_VISUAL,
                        lambda: self.qdrant.search_visual(text_visual_vec, revs, groups, 3, True),
                    )
                )
        for vec in image_vecs:
            jobs.append(
                (W_IMAGE, lambda vec=vec: self.qdrant.search_visual(vec, revs, groups, n, True))  # type: ignore[misc]
            )

        futures = [(w, _EXECUTOR.submit(fn)) for w, fn in jobs]
        channels = [(w, f.result()) for w, f in futures]
        exact = channels[2][1] if has_text else []
        non_empty = [(w, c) for w, c in channels if c]
        if not non_empty:
            return []

        fused = reciprocal_rank_fusion(
            ranked_lists=[c for _, c in non_empty],
            weights=[w for w, _ in non_empty],
            k=RRF_K,
            limit=n * 2,
        )
        fused = self.postgres.revalidate_elements(fused, sc.revision_ids, access_groups)
        if not fused:
            return []

        if not has_text:
            return fused[:top_k_rerank]

        raise_if_cancelled()  # the rerank is the slow step: skip it for a stopped request
        reranked = self.reranker.rerank(query=query, candidates=fused, top_k=top_k_rerank)
        # With uploaded photos, keep the best visual match visible even if text rerank drops it.
        if images and not any(el.minio_asset_key for el in reranked):
            top_visual = next((el for el in fused if el.minio_asset_key), None)
            if top_visual is not None:
                reranked = [*reranked[: max(0, top_k_rerank - 1)], top_visual]

        if not images and not exact and not self._has_grounding(query, reranked):
            return []  # abstain: evidence shares no code and too few query terms
        return reranked

    @staticmethod
    def _has_grounding(query: str, elements: list[RetrievedElement]) -> bool:
        """True if one element contains a query code, or most of the query's content terms.

        With OR-semantics lexical search, a single generic word can match; requiring term
        coverage (half of the terms, at least one) keeps out-of-domain questions from being "answered".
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
