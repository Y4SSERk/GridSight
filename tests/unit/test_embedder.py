"""Unit tests for embedding services."""

from __future__ import annotations

import pytest

from gridsight.ingestion import embedder as embedder_mod
from gridsight.ingestion.embedder import SentenceTransformerEmbeddingService


@pytest.fixture(autouse=True)
def _ignore_free_ram(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test here loads a real model (fakes or failing loaders): this machine's free memory,
    checked before a model load, must not decide them."""
    monkeypatch.setattr(embedder_mod, "_check_ram", lambda **_: None)


@pytest.mark.unit
def test_factory_returns_shared_service_for_configured_models() -> None:
    from unittest.mock import MagicMock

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


def _jina_layout_model(task: int = 1):  # type: ignore[no-untyped-def]
    """Embedding + linear layers carrying Jina's own LoRA layout (lora_A/lora_B, swap, scaling).

    `lora_forward` is a copy of Jina's (xlm-roberta-flash-implementation): it builds the whole
    adapted matrix on every call, and counts the calls.
    """
    import torch
    from torch import nn
    from torch.nn.utils import parametrize

    class JinaLora(nn.Module):
        calls = 0

        def __init__(self, fan_in: int, fan_out: int, layer_type: str) -> None:
            super().__init__()
            emb = layer_type == "embedding"
            self.swap = (lambda x: (x[1], x[0])) if emb else (lambda x: x)
            rank = 2
            if emb:
                self.lora_A = nn.Parameter(torch.randn(3, fan_in, rank) * 0.1)
                self.lora_B = nn.Parameter(torch.randn(3, rank, fan_out) * 0.1)
            else:
                self.lora_A = nn.Parameter(torch.randn(3, rank, fan_in) * 0.1)
                self.lora_B = nn.Parameter(torch.randn(3, fan_out, rank) * 0.1)
            self.scaling = 1 / rank
            self.dropout_fn = lambda x: x

        def lora_forward(self, x, current_task):  # type: ignore[no-untyped-def]
            JinaLora.calls += 1
            return (
                x
                + torch.matmul(
                    *self.swap(
                        (self.lora_B[current_task], self.dropout_fn(self.lora_A[current_task]))
                    )
                ).view(x.shape)
                * self.scaling
            )

        def forward(self, x):  # type: ignore[no-untyped-def]
            return x

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(10, 4)  # 10 rows: several merge slices once patched to 3
            self.lin = nn.Linear(4, 3)
            parametrize.register_parametrization(self.emb, "weight", JinaLora(10, 4, "embedding"))
            parametrize.register_parametrization(self.lin, "weight", JinaLora(4, 3, "linear"))

        def encode(self, texts, normalize_embeddings=True):  # type: ignore[no-untyped-def]
            ids = torch.arange(len(texts)) % 10
            lora_e = self.emb.parametrizations.weight[0]
            lora_l = self.lin.parametrizations.weight[0]
            with torch.no_grad():
                x = nn.functional.embedding(ids, lora_e.lora_forward(self.emb.weight, task))
                w = lora_l.lora_forward(self.lin.weight, task)
                return nn.functional.linear(x, w, self.lin.bias).numpy()

    torch.manual_seed(1)
    return Model(), JinaLora


def test_merge_task_lora_merges_jina_layout_slice_by_slice(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import numpy as np

    monkeypatch.setattr(embedder_mod, "_MERGE_ROWS", 3)
    model, lora_cls = _jina_layout_model()
    texts = [f"t{i}" for i in range(10)]
    before = model.encode(texts)
    lora_cls.calls = 0
    assert embedder_mod.merge_task_lora(model) is True
    # Neither the task probe nor the merge built a whole adapted matrix through lora_forward.
    assert lora_cls.calls == 0
    np.testing.assert_allclose(model.encode(texts), before, rtol=1e-6, atol=1e-7)


def test_light_unmerged_reference_is_bit_identical_to_jina() -> None:
    import numpy as np

    model, _ = _jina_layout_model()
    texts = [f"t{i}" for i in range(10)]
    expected = model.encode(texts)
    np.testing.assert_array_equal(embedder_mod._encode_unmerged_light(model, texts), expected)


def test_word_table_takes_half_the_memory_and_still_gives_float32_rows(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import torch

    monkeypatch.setattr(embedder_mod, "_MERGE_ROWS", 3)
    model, _ = _jina_layout_model()
    assert embedder_mod.merge_task_lora(model) is True
    before = model.emb(torch.arange(10))
    embedder_mod.store_word_table_in_half(model)

    assert model.emb.parametrizations.weight.original.dtype == torch.float16
    assert model.lin.parametrizations.weight.original.dtype == torch.float32
    # Jina's code types its buffers after the layer's first parameter.
    assert next(model.emb.parameters()).dtype == torch.float32
    rows = model.emb(torch.arange(10))
    assert rows.dtype == torch.float32
    torch.testing.assert_close(rows, before, rtol=2e-3, atol=1e-4)
