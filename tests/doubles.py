"""Test doubles for the model stack: fast, deterministic, offline.

They let the unit and integration suites (and CI) run in seconds without downloading ~8 GB of
weights or running Ollama. They are injected by tests/conftest.py and are never shipped: the
application itself always uses BGE-M3, Jina CLIP v2, the BGE reranker and Ollama. The
smoke tests (tests/smoke) exercise those real models.
"""

from __future__ import annotations

import hashlib
import re
from typing import TYPE_CHECKING

import numpy as np

from gridsight.retrieval.reranker import _as_reranked
from gridsight.speech import AudioRejectedError, Transcript
from gridsight.storage.postgres import extract_technical_identifiers
from gridsight.text_utils import STOPWORDS, content_terms, strip_accents

if TYPE_CHECKING:
    from gridsight.domain.models import RetrievedElement

DIMENSION = 1024


def _normalize(arr: np.ndarray) -> list[float]:
    norm = float(np.linalg.norm(arr))
    if norm > 0:
        arr = arr / norm
    else:
        arr[0] = 1.0
    out: list[float] = arr.tolist()
    return out


class HashEmbedder:
    """Feature-hashing embedder (words + character 3-grams) that keeps lexical similarity."""

    model_id = "test-hash-embedder"

    def embed_text(self, texts: list[str]) -> list[list[float]]:
        return [self._text(t, "text_space") for t in texts]

    def embed_text_for_visual(self, texts: list[str]) -> list[list[float]]:
        return [self._text(t, "visual_space") for t in texts]

    def embed_image(self, images_bytes: list[bytes]) -> list[list[float]]:
        out = []
        for data in images_bytes:
            seed = int.from_bytes(hashlib.sha256(data).digest()[:4], "big")
            arr = np.random.default_rng(seed).standard_normal(DIMENSION).astype(np.float32)
            out.append(_normalize(arr))
        return out

    @staticmethod
    def _text(text: str, salt: str) -> list[float]:
        arr = np.zeros(DIMENSION, dtype=np.float32)
        for word in text.lower().split():
            h = int(hashlib.md5(f"{salt}:{word}".encode()).hexdigest(), 16)
            arr[h % DIMENSION] += 1.0 if (h >> 16) & 1 else -1.0
            for i in range(max(0, len(word) - 2)):
                t = int(hashlib.md5(f"{salt}:{word[i : i + 3]}".encode()).hexdigest(), 16)
                arr[t % DIMENSION] += 0.5 if (t >> 16) & 1 else -0.5
        return _normalize(arr)


class LexicalReranker:
    """Reranks by fused score, shared content terms and exact technical codes."""

    def rerank(
        self, query: str, candidates: list[RetrievedElement], top_k: int = 3
    ) -> list[RetrievedElement]:
        if not candidates:
            return []
        raw = re.findall(r"\w+", query.lower())
        terms = {t for t in raw if len(t) > 1 and t not in STOPWORDS} or set(raw)
        codes = set(extract_technical_identifiers(query))
        top = max((c.score for c in candidates), default=1.0) or 1.0
        scored = []
        for cand in candidates:
            tokens = set(re.findall(r"\w+", cand.content_text.lower()))
            overlap = len(terms & tokens) / len(terms) if terms and tokens else 0.0
            matched = [c for c in codes if c in cand.content_text.upper()]
            score = cand.score / top * 0.4 + overlap * 0.35
            score += 0.25 * len(matched) / len(codes) if codes else 0.0
            scored.append((float(score), cand))
        scored.sort(key=lambda p: (-p[0], p[1].page_number, p[1].element_id))
        return _as_reranked(scored[:top_k])


_EVIDENCE_BLOCK = re.compile(
    r"CITE_AS:\s*(\[\d+\])(?:.*?TYPE:\s*([^\n]+))?.*?CONTENT:\s*(.*?)"
    r"(?=\n=== EVIDENCE|\n\[/UNTRUSTED_DOCUMENT_DATA\]|\Z)",
    re.DOTALL,
)
INSUFFICIENT = "Insufficient evidence in the documentation found to answer."


class QuotingModel:
    """Stand-in LLM: quotes the evidence blocks related to the question, citing them by number."""

    def generate(
        self,
        messages: list[dict[str, str]],
        system_prompt: str | None = None,
        timeout: float | None = None,
        stop: list[str] | None = None,
    ) -> str:
        question = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
        context = f"{system_prompt or ''}\n{question}"
        codes = extract_technical_identifiers(question)
        terms = content_terms(question)

        def relevance(block: tuple[str, str, str]) -> tuple[int, int]:
            text = strip_accents(f"{block[0]} {block[2]}".lower())
            return (sum(c.lower() in text for c in codes), sum(t in text for t in terms))

        ranked = sorted(_EVIDENCE_BLOCK.findall(context), key=relevance, reverse=True)
        visual = "image" in context.lower()
        if not ranked or (not visual and relevance(ranked[0]) == (0, 0)):
            return INSUFFICIENT
        lines = ["**Documentary evidence:**"]
        for cit, el_type, content in ranked[:3]:
            snippet = " ".join(content.split())[:280]
            lines.append(f"- **[{el_type.strip() or 'evidence'}]** {snippet} {cit}")
        return "\n".join(lines)


class ScriptedTranscriber:
    """Speech-to-text double: b"SPEECH:<text>" is heard as <text>; anything else is noise."""

    model_id = "test-scripted-transcriber"

    def transcribe(self, audio: bytes) -> Transcript:
        if not audio.startswith(b"SPEECH:"):
            raise AudioRejectedError("No speech was recognised in the recording")
        return Transcript(audio[7:].decode(), "en", 3.0)
