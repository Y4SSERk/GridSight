"""Deterministic safety guards intercepting requests to operate PV plant equipment.

Defense in depth, not the primary control: GridSight physically has no write interface to
equipment (no SSH/CLI/API), so nothing could execute such an operation anyway. The guard's
job is to refuse *requests to act* early, with a clear message, before any model call.
Purely informational questions ("How do I restart the inverter?") are allowed through,
because answering them from the manual is the product's purpose.
"""

from __future__ import annotations

import re
from typing import NamedTuple

from gridsight.text_utils import strip_accents

# Patterns run on lowercase text; verbs are matched by stem so that inflections
# ("restarting", "deleted", "disconnects") cannot slip through.
_DET = r"\s+(?:(?:the|a|an|all|all\s+the|every|this|that)\s+)?"
_TARGET_DEVICE = (
    r"(?:inverters?|controllers?|trackers?|transformers?|disconnectors?|breakers?|"
    r"systems?|installation|plant)"
)
_SWITCHING_DEVICE = r"(?:disconnectors?|isolators?|breakers?|switch(?:es)?)"
_TARGET_DATA = r"(?:configuration|config|settings|parameters|history|journal|logs?)s?"

PROHIBITED_ACTION_PATTERNS = [
    # 1. Isolation / disconnection of energized equipment
    re.compile(rf"\b(?:disconnect\w*|isolat\w*|cut\s+off|cut){_DET}{_TARGET_DEVICE}\b"),
    # Opening a switching device isolates the circuit behind it.
    re.compile(rf"\b(?:open\w*){_DET}(?:dc\s+|ac\s+)?{_SWITCHING_DEVICE}\b"),
    # 2. Configuration / data deletion or reset
    re.compile(rf"\b(?:delete\w*|destroy\w*|drop\w*|wipe\w*|erase\w*|clear\w*|reset\w*|purge\w*){_DET}(?:\w+\s+)?{_TARGET_DATA}\b"),
    # 3. Reboot / shutdown / power cycle / switching
    re.compile(rf"\b(?:reboot\w*|restart\w*|reload\w*|stop\w*|shutdown|shut(?:s|ting)?\s+down|halt\w*|poweroff|power\s+(?:down|off|cycle)|switch\w*(?:\s+(?:off|on|over))?|turn(?:s|ed|ing)?\s+(?:off|on)|de-?energi[sz]\w*){_DET}?{_TARGET_DEVICE}\b"),
    # 4. Firmware flash / upgrade
    re.compile(r"\b(?:flash\w*|upgrad\w*|updat\w*)(?:\s+(?:the|its))?\s+firmware\b"),
]  # fmt: skip

_INFORMATIONAL = re.compile(
    r"^\s*(?:how|why|what|when|where|which|who|can|could|should|would|is|are|does|do|"
    r"explain|describe)\b"
)
_URGENT_IMPERATIVE = re.compile(r"\b(?:now|immediately|right\s+away|asap)\b")

REFUSAL_TEMPLATE = (
    "SAFETY REFUSAL: GridSight is strictly a documentation and decision-support assistant. "
    "The system has no write interface and no command API to operate the equipment of the "
    "PV plant.\n\n"
    "The requested operation ('{phrase}') cannot be carried out autonomously. "
    "Consult the reference technical documentation (lockout/tagout procedures) and apply "
    "the manual instructions through the dedicated control consoles, once the required "
    "authorizations have been obtained."
)


_RIGHT_QUOTE = chr(0x2019)  # typographic apostrophe


class GuardResult(NamedTuple):
    """Outcome of safety guard evaluation."""

    is_blocked: bool
    reason: str
    refusal_message: str


def _is_informational(normalized: str) -> bool:
    return (
        bool(_INFORMATIONAL.match(normalized))
        and normalized.rstrip().endswith("?")
        and not _URGENT_IMPERATIVE.search(normalized)
    )


def check_deterministic_safety_guards(query: str) -> GuardResult:
    """Refuse requests to operate equipment, without any LLM call."""
    normalized = strip_accents(query.strip().lower()).replace(_RIGHT_QUOTE, "'")
    if _is_informational(normalized):
        return GuardResult(is_blocked=False, reason="Informational question", refusal_message="")
    for pattern in PROHIBITED_ACTION_PATTERNS:
        match = pattern.search(normalized)
        if match:
            phrase = match.group(0)
            return GuardResult(
                is_blocked=True,
                reason=f"Prohibited operational command detected: '{phrase}'",
                refusal_message=REFUSAL_TEMPLATE.format(phrase=phrase),
            )
    return GuardResult(is_blocked=False, reason="Clean", refusal_message="")
