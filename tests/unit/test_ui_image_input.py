"""Focused tests for UI image upload validation and multimodal retrieval handoff."""

from __future__ import annotations

from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID

from PIL import Image

from gridsight.domain.models import ElementType, MatchType, RetrievedElement
from gridsight.orchestration.graph import WorkflowOrchestrator
from gridsight.retrieval.service import RetrievalService
from gridsight.ui.common import MAX_IMAGE_SIZE_BYTES, validate_uploaded_images


def _make_image_bytes(fmt: str = "PNG") -> bytes:
    buf = BytesIO()
    Image.new("RGB", (16, 16), color=(30, 60, 120)).save(buf, format=fmt)
    return buf.getvalue()


def _fake_upload(name: str, data: bytes) -> SimpleNamespace:
    return SimpleNamespace(name=name, getvalue=lambda: data)


def test_validate_uploaded_images_accepts_valid_formats() -> None:
    """PNG, JPG, JPEG, and WEBP images within size limit pass validation."""
    uploads = [
        _fake_upload("diag1.png", _make_image_bytes("PNG")),
        _fake_upload("photo.jpg", _make_image_bytes("JPEG")),
        _fake_upload("photo2.jpeg", _make_image_bytes("JPEG")),
        _fake_upload("panel.webp", _make_image_bytes("WEBP")),
    ]
    valid, errors = validate_uploaded_images(uploads)
    assert errors == []
    assert [name for name, _ in valid] == ["diag1.png", "photo.jpg", "photo2.jpeg", "panel.webp"]


def test_validate_uploaded_images_rejects_invalid_extension_size_and_corrupt() -> None:
    """Unsupported extensions, oversized files, empty files, and corrupt bytes are rejected."""
    uploads = [
        _fake_upload("notes.txt", b"hello"),
        _fake_upload("empty.png", b""),
        _fake_upload("huge.png", b"x" * (MAX_IMAGE_SIZE_BYTES + 1)),
        _fake_upload("corrupt.jpg", b"not-a-valid-image"),
    ]
    valid, errors = validate_uploaded_images(uploads)
    assert valid == []
    assert len(errors) == 4
    assert "Unsupported file type" in errors[0]
    assert "empty" in errors[1]
    assert "8 MB" in errors[2]  # the API's per-image limit
    assert "Invalid or corrupted" in errors[3]


def _make_element(elem_id: str, match_type: MatchType) -> RetrievedElement:
    return RetrievedElement(
        element_id=elem_id,
        document_id="PV-DOC-001",
        revision_id=UUID("410a4548-111a-40b0-abaa-377d3eceb0e2"),
        page_number=4,
        element_type=ElementType.FIGURE
        if match_type == MatchType.VISUAL
        else ElementType.TEXT_PARA,
        content_text=f"Content for {elem_id} about alert AL-01",
        content_hash_sha256=f"hash-{elem_id}",
        score=0.9,
        match_type=match_type,
        minio_asset_key=f"diagrams/{elem_id}.png" if match_type == MatchType.VISUAL else None,
    )


def _build_mock_retrieval_service() -> RetrievalService:
    pg = MagicMock()
    rev_id = UUID("410a4548-111a-40b0-abaa-377d3eceb0e2")
    pg.get_active_revisions.return_value = {
        rev_id: {"document_id": "PV-DOC-001", "revision": "1.1", "embedding_model": "test|models"}
    }
    pg.search_lexical.return_value = [_make_element("TXT-01", MatchType.FTS)]
    pg.search_exact_identifiers.return_value = []
    pg.revalidate_elements.side_effect = lambda candidates, *_a, **_k: candidates

    qdrant = MagicMock()
    qdrant.search_text.return_value = [_make_element("TXT-02", MatchType.DENSE_TEXT)]
    qdrant.search_visual.return_value = [_make_element("FIG-01", MatchType.VISUAL)]

    embedder = MagicMock()
    embedder.model_id = "test|models"
    embedder.embed_text.return_value = [[0.1] * 1024]
    embedder.embed_text_for_visual.return_value = [[0.2] * 1024]
    embedder.embed_image.return_value = [[0.3] * 1024]

    reranker = MagicMock()
    reranker.rerank.side_effect = lambda query, candidates, top_k=3: candidates[:top_k]

    citation_verifier = MagicMock()
    citation_verifier.verify_citations.return_value = None

    return RetrievalService(
        postgres=pg,
        qdrant=qdrant,
        embedder=embedder,
        reranker=reranker,
        citation_verifier=citation_verifier,
    )


def test_retrieval_and_orchestrator_text_only_image_only_and_combined() -> None:
    """Verify text-only, image-only, and text+image flows through WorkflowOrchestrator."""
    img_bytes = _make_image_bytes("PNG")

    # 1. Text-only
    svc_text = _build_mock_retrieval_service()
    model_client = MagicMock()
    model_client.generate.return_value = (
        "Text-only response [DOC: PV-DOC-001 REV: 1.1 PAGE: 4 ELEM: TXT-01]."
    )
    orch_text = WorkflowOrchestrator(
        retrieval_service=svc_text,
        mcp_service=MagicMock(),
        approval_manager=MagicMock(),
        model_client=model_client,
    )
    res_text = orch_text.run(query="Alert AL-01", images=None, access_groups=["technicians"])
    assert res_text["retrieved_evidence"]
    svc_text.embedder.embed_image.assert_not_called()  # type: ignore[attr-defined]

    # 2. Image-only
    svc_img = _build_mock_retrieval_service()
    model_client_img = MagicMock()
    model_client_img.generate.return_value = (
        "Visual reference [DOC: PV-DOC-001 REV: 1.1 PAGE: 4 ELEM: FIG-01]."
    )
    orch_img = WorkflowOrchestrator(
        retrieval_service=svc_img,
        mcp_service=MagicMock(),
        approval_manager=MagicMock(),
        model_client=model_client_img,
    )
    res_img = orch_img.run(query="", images=[img_bytes], access_groups=["technicians"])
    svc_img.embedder.embed_image.assert_called_once_with([img_bytes])  # type: ignore[attr-defined]
    svc_img.reranker.rerank.assert_not_called()  # type: ignore[attr-defined]
    assert any(el.element_id == "FIG-01" for el in res_img["retrieved_evidence"])
    sys_prompt = model_client_img.generate.call_args.kwargs["system_prompt"]
    assert "image alone" in sys_prompt

    # 3. Text + images combined
    svc_combo = _build_mock_retrieval_service()
    model_client_combo = MagicMock()
    model_client_combo.generate.return_value = "Combined response."
    orch_combo = WorkflowOrchestrator(
        retrieval_service=svc_combo,
        mcp_service=MagicMock(),
        approval_manager=MagicMock(),
        model_client=model_client_combo,
    )
    res_combo = orch_combo.run(
        query="Check diagram for AL-01", images=[img_bytes], access_groups=["technicians"]
    )
    svc_combo.embedder.embed_image.assert_called_once_with([img_bytes])  # type: ignore[attr-defined]
    svc_combo.reranker.rerank.assert_called_once()  # type: ignore[attr-defined]
    returned_ids = {el.element_id for el in res_combo["retrieved_evidence"]}
    assert "FIG-01" in returned_ids
    assert returned_ids & {"TXT-01", "TXT-02"}
