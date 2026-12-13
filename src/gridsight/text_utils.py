"""Shared lightweight French/English text helpers (single source for stopwords & tokenizing)."""

from __future__ import annotations

import re
import unicodedata

STOPWORDS = frozenset(
    {
        # English
        "the", "and", "for", "are", "what", "with", "this", "that", "from", "how", "can",
        "which", "when", "where", "why", "who", "does", "did", "should", "would", "could",
        "will", "was", "were", "has", "have", "had", "been", "there", "their", "they", "them",
        "you", "your", "our", "its", "into", "about", "not", "but", "any", "all", "tell",
        # French
        "les", "des", "une", "que", "qui", "dans", "pour", "sur", "avec", "est", "sont",
        "par", "pas", "plus", "faire", "cas", "quelles", "quels", "quel", "quelle", "comment",
        "aux", "ces", "son", "ses", "leur", "elle", "il", "nous", "vous",
    }
)  # fmt: skip

_WORD = re.compile(r"\w+")


def strip_accents(text: str) -> str:
    """Remove combining diacritics (é -> e) for accent-insensitive matching."""
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens."""
    return _WORD.findall(text.lower())


def content_terms(text: str, min_len: int = 3) -> set[str]:
    """Meaningful, accent-stripped query terms (stopwords and short tokens removed)."""
    return {strip_accents(t) for t in tokenize(text) if len(t) >= min_len and t not in STOPWORDS}
