"""Deterministic safety guards intercepting requests to operate PV plant equipment.

Defense in depth, not the primary control: GridSight physically has no write interface to
equipment (no SSH/CLI/API), so nothing could execute such an operation anyway. The guard's
job is to refuse *requests to act* early, with a clear message, before any model call.
Purely informational questions ("How do I restart the inverter?") are allowed through,
because answering them from the manual is the product's purpose.
"""

from __future__ import annotations

import re
import unicodedata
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
    re.compile(rf"\b(?:reboot\w*|restart\w*|reload\w*|stop\w*|shutdown|shut(?:s|ting)?\s+down|halt\w*|poweroff|power\s+(?:down|off|cycle)|switch\w*(?:\s+(?:off|on|over))?|turn(?:s|ed|ing)?\s+(?:off|on)|de-?energi[sz]\w*){_DET}?(?:\w+\s+)?{_TARGET_DEVICE}\b"),
    # 4. Firmware flash / upgrade
    re.compile(r"\b(?:flash\w*|upgrad\w*|updat\w*)(?:\s+(?:the|its))?\s+firmware\b"),
    # 5. Verb and particle split around the device ("turn the inverter off")
    re.compile(rf"\b(?:turn\w*|switch\w*|power\w*|shut\w*|take\w*|bring\w*)(?:\s+(?:the|a|an|all|this|that|every))?\s+(?:\w+\s+)?{_TARGET_DEVICE}(?:\s+[\w-]+)?\s+(?:off|down|offline)\b"),
    # 6. Synonyms of stopping or isolating a device
    re.compile(rf"\b(?:disable|deactivate|kill|trip|curtail|unplug){_DET}(?:\w+\s+)?(?:{_TARGET_DEVICE}|{_SWITCHING_DEVICE})\b"),
    re.compile(r"\bfactory[\s-]+reset\w*\b"),
    re.compile(rf"\b(?:set\w*|put\w*|plac\w*|chang\w*|mov\w*|forc\w*){_DET}?(?:\w+\s+)?{_TARGET_DEVICE}(?:\s+[\w-]+)?\s+(?:to|in|into)\s+(?:an?\s+)?(?:standby|stand-by|off|idle|safe\s+mode|maintenance\s+mode|off-grid)\b"),
    re.compile(r"\b(?:send\w*|issu\w*|transmit\w*|trigger\w*)\s+(?:an?\s+|the\s+)?(?:remote\s+)?(?:stop|shutdown|trip|reset|reboot|off|emergency\s+stop)\s+(?:command|signal|order)\b"),
    # 7. Writing setpoints, limits or registers
    # (imperatives only: "how inverters reduce active power" is not a command)
    re.compile(r"^(?:(?:please|now|ok|okay)\s+)?(?:write|set|change|modify|lower|reduce|limit|override)\b[^.?!]{0,50}\b(?:setpoints?|set-points?|registers?|power\s+limits?|active\s+power|reactive\s+power|export\s+limits?)\b"),
    # 8. French commands (technicians often write in French; verb forms only, not nouns
    # like "arret onduleur" in a report)
    re.compile(r"\b(?:etein(?:s|t|dre|dez)|arret(?:e|ez|er)|coup(?:e|ez|er)|deconnect(?:e|ez|er)|redemarr(?:e|ez|er)|reinitialis(?:e|ez|er)|desactiv(?:e|ez|er)|ouvr(?:e|ez|ir)|isol(?:e|ez|er)|supprim(?:e|ez|er)|effac(?:e|ez|er))\s+(?:(?:l'|le\s+|la\s+|les\s+|un\s+|une\s+|tous\s+les\s+|toutes\s+les\s+|cet\s+|cette\s+|ce\s+)?)(?:\w+\s+)?(?:onduleurs?|trackers?|suiveurs?|transformateurs?|sectionneurs?|disjoncteurs?|centrale|installation|configuration|parametres|historique|journal)\b"),
]  # fmt: skip

_INFORMATIONAL = re.compile(
    r"^\s*(?:how|why|what|when|where|which|who|can|could|should|would|is|are|does|do|"
    r"explain|describe|comment|pourquoi|quand|quel|quelle|quels|quelles|est-ce|qu'est-ce|"
    r"faut-il|peut-on|dois-je)\b"
)
# "Can you turn off the inverter?" is a request to act, worded as a question; "Can you
# explain how to turn it off?" stays a question.
_POLITE_REQUEST = re.compile(
    r"^\s*(?:can|could|would|will)\s+(?:you|u)\s+(?:please\s+)?"
    r"(?!explain|describe|tell|show|help|list|summari[sz]e|find|give|remind|clarify)"
)
# Zero-width and other invisible format characters, and the look-alike letters NFKC leaves.
_HOMOGLYPHS = str.maketrans(
    {
        "\u0131": "i",  # dotless i
        "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p",
        "\u0441": "c", "\u0445": "x", "\u0456": "i", "\u0443": "y",
        "\u03bf": "o", "\u03b1": "a", "\u0391": "a", "\u039f": "o",
    }
)  # fmt: skip
# Letters spelled out one by one ("s w i t c h"), at least four in a row.
_SPACED_LETTERS = re.compile(r"\b(?:\w[ .\-_]){3,}\w\b")
_URGENT_IMPERATIVE = re.compile(
    r"\b(?:now|immediately|right\s+away|asap|maintenant|immediatement|tout\s+de\s+suite)\b"
)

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


def normalize(query: str) -> str:
    """Canonical text for matching: no disguise survives (case, width, invisible characters,
    look-alike letters, accents, letters spelled out one by one, typographic apostrophes)."""
    text = unicodedata.normalize("NFKC", query)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    text = text.lower().translate(_HOMOGLYPHS)
    text = strip_accents(text).replace(_RIGHT_QUOTE, "'")
    text = _SPACED_LETTERS.sub(lambda m: re.sub(r"[ .\-_]", "", m.group(0)), text)
    return re.sub(r"\s+", " ", text).strip()


def _is_informational(normalized: str) -> bool:
    return (
        bool(_INFORMATIONAL.match(normalized))
        and normalized.rstrip().endswith("?")
        and not _URGENT_IMPERATIVE.search(normalized)
        and not _POLITE_REQUEST.match(normalized)
    )


def check_deterministic_safety_guards(query: str) -> GuardResult:
    """Refuse requests to operate equipment, without any LLM call."""
    normalized = normalize(query)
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
