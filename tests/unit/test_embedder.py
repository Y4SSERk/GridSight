"""Unit tests for embedding services."""

from __future__ import annotations

import pytest

from gridsight.ingestion import embedder as embedder_mod
from gridsight.ingestion.embedder import SentenceTransformerEmbeddingService


@pytest.mark.unit
def test_factory_returns_shared_service_for_configured_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import MagicMock

    monkeypatch.setattr(embedder_mod, "_check_ram", lambda **_: None)
    embedder_mod._shared_service.cache_clear()
    settings = MagicMock(
        text_embedding_model="BAAI/bge-m3",
        visual_embedding_model="jina/x",
        text_embedding_revision="abc123",
        visual_embedding_revision="",
    )
    try:
        svc = embedder_mod.get_embedding_service(settings)
        assert isinstance(svc, SentenceTransformerEmbeddingService)
        # The pinned commit is part of the identity; an empty pin means "unpinned".
        assert svc.model_id == "BAAI/bge-m3@abc123|jina/x"
        assert svc.text_revision == "abc123" and svc.visual_revision is None
        assert embedder_mod.get_embedding_service(settings) is svc  # weights loaded once
    finally:
        embedder_mod._shared_service.cache_clear()


@pytest.mark.unit
def test_embedding_service_empty_batches() -> None:
    from gridsight.ingestion.embedder import SentenceTransformerEmbeddingService

    svc = SentenceTransformerEmbeddingService()
    # When empty list is passed, no model calls should be made and empty list returned
    assert svc.embed_text([]) == []
    assert svc.embed_image([]) == []
    assert svc.embed_text_for_visual([]) == []


@pytest.mark.unit
def test_embedding_service_dimension_mismatch_raises() -> None:
    from unittest.mock import MagicMock

    import numpy as np

    from gridsight.ingestion.embedder import SentenceTransformerEmbeddingService

    svc = SentenceTransformerEmbeddingService(target_dim=1024)
    # Mock text model returning 768 dimensions instead of 1024
    mock_model = MagicMock()
    mock_model.encode.return_value = [np.ones(768, dtype=np.float32)]
    svc._text_model = mock_model

    with pytest.raises(ValueError, match="Embedding dimension mismatch: expected 1024, got 768"):
        svc.embed_text(["test text"])


@pytest.mark.unit
def test_embedding_service_zero_norm_raises() -> None:
    from unittest.mock import MagicMock

    import numpy as np

    from gridsight.ingestion.embedder import SentenceTransformerEmbeddingService

    svc = SentenceTransformerEmbeddingService(target_dim=1024)
    mock_model = MagicMock()
    mock_model.encode.return_value = [np.zeros(1024, dtype=np.float32)]
    svc._text_model = mock_model

    with pytest.raises(ValueError, match="Zero-norm embedding vector encountered"):
        svc.embed_text(["zero text"])


@pytest.mark.unit
def test_embedding_service_image_rgb_conversion() -> None:
    from io import BytesIO
    from unittest.mock import MagicMock

    import numpy as np
    from PIL import Image

    from gridsight.ingestion.embedder import SentenceTransformerEmbeddingService

    svc = SentenceTransformerEmbeddingService(target_dim=1024)
    mock_visual = MagicMock()
    # Mock returns valid 1024-dim vector
    mock_visual.encode.return_value = [np.ones(1024, dtype=np.float32)]
    svc._visual_model = mock_visual

    # Create grayscale image in memory
    buf = BytesIO()
    img = Image.new("L", (10, 10), color=128)
    img.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    result = svc.embed_image([img_bytes])
    assert len(result) == 1
    assert len(result[0]) == 1024

    # Verify visual model received Image converted to RGB mode
    encoded_images = mock_visual.encode.call_args[0][0]
    assert len(encoded_images) == 1
    assert encoded_images[0].mode == "RGB"


@pytest.mark.unit
def test_embedding_service_model_loading_failure_not_silent() -> None:
    from unittest.mock import patch

    from gridsight.ingestion.embedder import SentenceTransformerEmbeddingService

    svc = SentenceTransformerEmbeddingService(text_model_name="nonexistent/model")

    with (
        patch(
            "sentence_transformers.SentenceTransformer", side_effect=RuntimeError("Model not found")
        ),
        pytest.raises(RuntimeError, match="Model not found"),
    ):
        svc.embed_text(["trigger load failure"])


@pytest.mark.unit
def test_embedding_service_visual_model_failure_not_silent() -> None:
    from io import BytesIO
    from unittest.mock import patch

    from PIL import Image

    from gridsight.ingestion.embedder import SentenceTransformerEmbeddingService

    svc = SentenceTransformerEmbeddingService(visual_model_name="nonexistent/visual_model")

    buf = BytesIO()
    Image.new("RGB", (5, 5)).save(buf, format="PNG")
    img_bytes = buf.getvalue()

    with patch(
        "sentence_transformers.SentenceTransformer",
        side_effect=RuntimeError("Visual model download failed"),
    ):
        with pytest.raises(RuntimeError, match="Visual model download failed"):
            svc.embed_image([img_bytes])

        with pytest.raises(RuntimeError, match="Visual model download failed"):
            svc.embed_text_for_visual(["trigger query"])


def _fake_lora_model(tasks_used: list[int]):  # type: ignore[no-untyped-def]
    """A tiny model with Jina-style task-LoRA parametrizations (adapter re-applied per call)."""
    import torch
    from torch import nn
    from torch.nn.utils import parametrize

    class TaskLora(nn.Module):
        def __init__(self, out_f: int, in_f: int) -> None:
            super().__init__()
            self.delta = nn.Parameter(torch.randn(3, out_f, in_f) * 0.1)

        def lora_forward(self, x, current_task):  # type: ignore[no-untyped-def]
            return x + self.delta[current_task]

        def forward(self, x):  # type: ignore[no-untyped-def]
            return x

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a, self.b = nn.Linear(4, 4), nn.Linear(4, 2)
            for layer in (self.a, self.b):
                parametrize.register_parametrization(layer, "weight", TaskLora(*layer.weight.shape))

        def _lin(self, layer, x, task):  # type: ignore[no-untyped-def]
            w = layer.parametrizations.weight[0].lora_forward(layer.weight, current_task=task)
            return torch.nn.functional.linear(x, w, layer.bias)

        def encode(self, texts, normalize_embeddings=True):  # type: ignore[no-untyped-def]
            x = torch.ones(len(texts), 4)
            outs = [self._lin(self.b, self._lin(self.a, x, t), t) for t in tasks_used]
            return sum(outs).detach().numpy()

    torch.manual_seed(0)
    return Model()


def test_merge_task_lora_keeps_vectors_and_guards_other_tasks() -> None:
    import numpy as np

    model = _fake_lora_model([1])
    before = model.encode(["x"])
    assert embedder_mod.merge_task_lora(model) is True
    np.testing.assert_allclose(model.encode(["x"]), before, rtol=1e-5, atol=1e-6)
    # The adapter is applied once; a call for any other task fails loudly instead of lying.
    with pytest.raises(RuntimeError, match="merged for task 1"):
        model.a.parametrizations.weight[0].lora_forward(model.a.weight, current_task=2)


def test_merge_task_lora_skips_models_using_several_tasks() -> None:
    import numpy as np

    model = _fake_lora_model([0, 2])
    before = model.encode(["x"])
    assert embedder_mod.merge_task_lora(model) is False
    np.testing.assert_allclose(model.encode(["x"]), before)
