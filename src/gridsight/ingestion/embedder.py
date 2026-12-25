"""Embedding services: BGE-M3 for text, Jina CLIP v2 for images and text-to-figure search."""

from __future__ import annotations

import gc
import logging
from functools import lru_cache
from typing import Any, Protocol

import numpy as np

from gridsight.config import Settings, get_settings
from gridsight.inference import model_slot

logger = logging.getLogger(__name__)

# Images encoded per forward pass. Working memory grows with it (measured on 3 photos: 260 MB
# one at a time, 760 MB together) and on CPU a larger batch is hardly faster (33 s against 30).
IMAGE_BATCH_SIZE = 1

_LORA_PROBE = "Wiring diagram of an inverter"


def _lora_layers(model: Any) -> list[Any]:
    """Modules whose weight carries a task-LoRA parametrization (Jina's XLM-RoBERTa flash)."""
    layers = []
    for module in model.modules():
        params = getattr(module, "parametrizations", None)
        if params is not None and "weight" in params and hasattr(params.weight[0], "lora_forward"):
            layers.append(module)
    return layers


# Rows of a weight matrix merged per step: bounds the temporary of the embedding table's
# adapter (250k x 1024 floats, 1 GB whole) to ~64 MB.
_MERGE_ROWS = 16384


def _patch_lora_forward(layers: list[Any], make: Any) -> list[tuple[Any, Any]]:
    """Replace each layer's `lora_forward` by `make(param, original)`; returns what to restore."""
    originals = []
    for layer in layers:
        param = layer.parametrizations.weight[0]
        originals.append((param, param.lora_forward))
        param.lora_forward = make(param, param.lora_forward)
    return originals


def _restore_lora_forward(originals: list[tuple[Any, Any]]) -> None:
    for param, original in originals:
        param.lora_forward = original


def _lora_factors(param: Any, task: int, shape: Any) -> tuple[Any, Any] | None:
    """(left, right) with `weight + left @ right * scaling` the adapted weight, or None.

    Mirrors Jina's `lora_forward` (`X + matmul(*swap((B[t], A[t]))).view(X.shape) * scaling`);
    None when its attributes or shapes differ from that layout (the caller then merges whole).
    """
    try:
        left, right = param.swap((param.lora_B[task], param.dropout_fn(param.lora_A[task])))
    except AttributeError, TypeError, IndexError:
        return None
    if left.dim() != 2 or right.dim() != 2 or (left.shape[0], right.shape[1]) != tuple(shape):
        return None
    return left, right


def _adapted_in_place(param: Any, x: Any, current_task: Any) -> Any:
    """Jina's `lora_forward` result with one full-size temporary instead of three.

    Same operations in the same order (`delta * scaling`, then `+ X`; IEEE addition is
    commutative), so the values are bit-identical; None when the layout is not Jina's.
    """
    factors = _lora_factors(param, int(current_task), x.shape)
    if factors is None:
        return None
    left, right = factors
    out = left @ right
    out.mul_(param.scaling)
    out.add_(x)
    return out


def merge_task_lora(model: Any) -> bool:
    """Fold the LoRA adapter of the task the text encoder uses into its weights, once.

    Jina CLIP v2's text tower re-applies its task adapter to every weight matrix (embedding
    table included) on every call, which costs seconds per query on CPU whatever the text
    length. When a single task is used, merging it once gives the same vectors for a fraction
    of the cost. Returns True when merged; the caller verifies the vectors are unchanged.

    Memory: an unmerged call materialises the adapted embedding table (1 GB at float32) in
    several temporaries, enough to exhaust an 8 GB Docker VM next to the other models. The
    task is therefore found with the adapter skipped (that probe's output is discarded), and
    the merge adds it in place, a slice of rows at a time.
    """
    import torch

    layers = _lora_layers(model)
    if not layers:
        return False
    seen: set[int] = set()

    def recording(_param: Any, _original: Any) -> Any:
        def record(x: Any, current_task: Any) -> Any:
            seen.add(int(current_task))
            return x  # adapter skipped: only the task id is wanted here

        return record

    originals = _patch_lora_forward(layers, recording)
    try:
        with torch.inference_mode():
            model.encode([_LORA_PROBE], normalize_embeddings=True)
    finally:
        _restore_lora_forward(originals)
    if len(seen) != 1:
        logger.info("Jina text LoRA not merged: tasks used %s", sorted(seen))
        return False
    task = seen.pop()

    def merged(x: Any, current_task: Any, _task: int = task) -> Any:
        if int(current_task) != _task:
            raise RuntimeError(f"LoRA merged for task {_task}, called with {current_task}")
        return x

    with torch.no_grad():
        for layer in layers:
            weight = layer.parametrizations.weight
            param = weight[0]
            base = weight.original
            factors = _lora_factors(param, task, base.shape)
            if factors is None:
                base.copy_(param.lora_forward(base, current_task=task))
            else:
                left, right = factors
                for start in range(0, base.shape[0], _MERGE_ROWS):
                    rows = slice(start, start + _MERGE_ROWS)
                    delta = left[rows] @ right
                    delta.mul_(param.scaling)
                    base[rows].add_(delta)
            param.lora_forward = merged
    return True


def store_word_table_in_half(model: Any) -> None:
    """Keep the merged word-embedding table in float16; the rows a text uses are converted back.

    The table (250k x 1024) takes 1 GB in float32 and 500 MB so; it is published in float16, and
    a query reads a few rows of it. It becomes a buffer because Jina's code sizes its work in
    the type of the layer's first parameter, which must stay float32. The caller verifies the
    vectors.
    """
    import torch

    for layer in _lora_layers(model):
        if isinstance(layer, torch.nn.Embedding) and layer.num_embeddings > _MERGE_ROWS:
            weight: Any = getattr(layer, "parametrizations").weight  # noqa: B009
            table = weight.original.data.half()
            del weight.original
            weight.register_buffer("original", table)
            layer.register_forward_hook(lambda _layer, _inputs, rows: rows.float())


def _encode_unmerged_light(model: Any, texts: list[str]) -> Any:
    """Encode with the task adapters applied as Jina does, but one temporary per weight."""
    layers = _lora_layers(model)

    def light(param: Any, original: Any) -> Any:
        def forward(x: Any, current_task: Any) -> Any:
            out = _adapted_in_place(param, x, current_task)
            return original(x, current_task=current_task) if out is None else out

        return forward

    originals = _patch_lora_forward(layers, light)
    try:
        return model.encode(texts, normalize_embeddings=True)
    finally:
        _restore_lora_forward(originals)


class EmbeddingService(Protocol):
    """Protocol for embedding generation across dense text and visual search spaces.

    `model_id` identifies the models that produced the vectors; it is stored with each ingested
    revision, and queries refuse revisions embedded by other models (incomparable vectors).
    """

    model_id: str

    def embed_text(self, texts: list[str]) -> list[list[float]]:
        """Generate 1024-dimensional normalized dense embeddings for text chunks and text queries.

        Operates in the dense text space (BGE-M3).
        """
        ...

    def embed_image(self, images_bytes: list[bytes]) -> list[list[float]]:
        """Generate 1024-dimensional normalized dense embeddings for figure images and user photos.

        Operates in the visual multimodal space (Jina CLIP v2 image encoder).
        """
        ...

    def embed_text_for_visual(self, texts: list[str]) -> list[list[float]]:
        """Generate 1024-dimensional normalized dense embeddings for text queries searching figures.

        Operates in the shared visual multimodal space (Jina CLIP v2 text encoder).
        """
        ...


def embedding_model_id(
    text_model: str, visual_model: str, text_revision: str = "", visual_revision: str = ""
) -> str:
    """Identity of the vectors an embedder produces (stored with every ingested revision).

    Includes the pinned model commits: the same model name at another commit can produce
    different vectors, which must not be mixed with an existing index.
    """

    def _part(name: str, rev: str) -> str:
        return f"{name}@{rev}" if rev else name

    return f"{_part(text_model, text_revision)}|{_part(visual_model, visual_revision)}"


def _check_ram(min_free_gib: float = 1.0) -> None:
    """Check that at least *min_free_gib* GiB of RAM is available.

    On a 16 GB RAM machine with Ollama and Docker services running, available RAM
    typically ranges between 1.5 and 3.0 GiB. Models are loaded lazily on demand
    (~1.1 GiB for BGE-M3 text encoder, ~1.2 GiB for Jina CLIP v2 visual encoder).
    We require >=1.0 GiB free memory per lazy loading stage to avoid triggering OOM.
    """
    import psutil

    free_gib = psutil.virtual_memory().available / (1024**3)
    if free_gib < min_free_gib:
        raise RuntimeError(
            f"Insufficient free RAM ({free_gib:.1f} GiB). "
            f"Loading the models requires >={min_free_gib:.1f} GiB free memory on CPU."
        )


class SentenceTransformerEmbeddingService:
    """Dense text & multimodal embedding service.

    Text embeddings: BAAI/bge-m3  (1024 dimensions)
    Image embeddings: jinaai/jina-clip-v2  (1024 dimensions, shared text/image space)

    Models are loaded lazily on first use and held as shared singleton instances to
    avoid reloading them for every query.  On a 16 GB RAM machine, loading models
    lazily consumes approximately 1.1-1.2 GiB each.

    Raises RuntimeError explicitly if model loading fails — never falls back to placeholder
    vectors.
    """

    def __init__(
        self,
        text_model_name: str = "BAAI/bge-m3",
        visual_model_name: str = "jinaai/jina-clip-v2",
        target_dim: int = 1024,
        text_revision: str = "",
        visual_revision: str = "",
    ) -> None:
        # Guard runs before any weight is touched so we fail fast.
        _check_ram(min_free_gib=1.0)

        self.text_model_name = text_model_name
        self.visual_model_name = visual_model_name
        self.text_revision = text_revision or None
        self.visual_revision = visual_revision or None
        self.model_id = embedding_model_id(
            text_model_name, visual_model_name, text_revision, visual_revision
        )
        self.target_dim = target_dim
        self._text_model: Any = None
        self._visual_model: Any = None

    def _get_text_model(self) -> Any:
        with model_slot():
            if self._text_model is None:
                from sentence_transformers import SentenceTransformer

                self._text_model = SentenceTransformer(
                    self.text_model_name, revision=self.text_revision
                )
            return self._text_model

    def _get_visual_model(self) -> Any:
        with model_slot():
            if self._visual_model is None:
                self._visual_model = self._load_visual_model()
            return self._visual_model

    def _load_visual_model(self) -> Any:
        """Load Jina CLIP and merge its text-task adapter if that leaves the vectors unchanged."""
        from sentence_transformers import SentenceTransformer

        def load() -> Any:
            return SentenceTransformer(
                self.visual_model_name, revision=self.visual_revision, trust_remote_code=True
            )

        def reload(discarded: list[Any]) -> Any:
            discarded.clear()  # never hold two copies of the weights (~3.5 GB each)
            gc.collect()
            return load()

        held = [load()]
        model = held[0]
        before = _encode_unmerged_light(model, [_LORA_PROBE])[0]
        try:
            merged = merge_task_lora(model)
        except Exception:
            logger.exception("Jina text LoRA merge failed; reloading the unmerged model")
            del model
            return reload(held)
        if not merged:
            return model
        store_word_table_in_half(model)
        after = model.encode([_LORA_PROBE], normalize_embeddings=True)[0]
        similarity = float(np.dot(before, after))
        if similarity < 0.9999:
            logger.error(
                "Jina text LoRA merge changed the vectors (cosine %.6f); reloading unmerged",
                similarity,
            )
            del model
            return reload(held)
        logger.info("Jina text LoRA merged once at load (probe cosine %.6f)", similarity)
        return model

    def warm_up(self) -> None:
        """Load both encoders now instead of on the first query."""
        self._get_text_model()
        self._get_visual_model()

    def release_text_model(self) -> None:
        """Free the text encoder (~2.3 GB); it is loaded again on next use."""
        with model_slot():
            self._text_model = None
            gc.collect()

    @staticmethod
    def _encode(model: Any, inputs: list[Any], batch_size: int = 32) -> list[list[float]]:
        with model_slot():
            embeddings = model.encode(inputs, normalize_embeddings=True, batch_size=batch_size)
        return [emb.tolist() for emb in embeddings]

    def embed_text(self, texts: list[str]) -> list[list[float]]:
        """Encode text using BGE-M3 text encoder."""
        if not texts:
            return []
        return self._validate_and_normalize(self._encode(self._get_text_model(), texts))

    def embed_image(self, images_bytes: list[bytes]) -> list[list[float]]:
        """Encode images using Jina CLIP v2 image encoder with context-managed RGB conversion."""
        if not images_bytes:
            return []
        from io import BytesIO

        from PIL import Image

        model = self._get_visual_model()
        images = []
        for b in images_bytes:
            with Image.open(BytesIO(b)) as img:
                images.append(img.convert("RGB"))
        return self._validate_and_normalize(self._encode(model, images, IMAGE_BATCH_SIZE))

    def embed_text_for_visual(self, texts: list[str]) -> list[list[float]]:
        """Encode text query in Jina CLIP v2 shared space using its text encoder."""
        if not texts:
            return []
        return self._validate_and_normalize(self._encode(self._get_visual_model(), texts))

    def _validate_and_normalize(self, embeddings_list: list[list[float]]) -> list[list[float]]:
        """Strictly validate dimension and L2-normalize before vectors reach storage.

        Raises ValueError if any vector does not match target_dim (no silent truncation/padding).
        """
        arr = np.asarray(embeddings_list, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.target_dim:
            got = arr.shape[1] if arr.ndim == 2 else arr.shape
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.target_dim}, got {got}. "
                "Vectors are never silently padded or truncated."
            )
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        if np.any(norms == 0.0):
            raise ValueError("Zero-norm embedding vector encountered; cannot L2 normalize.")
        result: list[list[float]] = (arr / norms).tolist()
        return result


@lru_cache(maxsize=2)
def _shared_service(
    text_model: str, visual_model: str, text_revision: str, visual_revision: str
) -> SentenceTransformerEmbeddingService:
    """One process-wide embedder per model pair: ingestion and retrieval share weights."""
    return SentenceTransformerEmbeddingService(
        text_model, visual_model, text_revision=text_revision, visual_revision=visual_revision
    )


def get_embedding_service(settings: Settings | None = None) -> EmbeddingService:
    """Shared embedding service for the configured models (loaded lazily, never simulated)."""
    cfg = settings or get_settings()
    return _shared_service(
        cfg.text_embedding_model,
        cfg.visual_embedding_model,
        cfg.text_embedding_revision,
        cfg.visual_embedding_revision,
    )
