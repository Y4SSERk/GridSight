"""Deterministic safety guards intercepting requests to operate PV plant equipment.

Defense in depth, not the primary control: GridSight physically has no write interface to
equipment (no SSH/CLI/API), so nothing could execute such an operation anyway. The guard's
job is to refuse *requests to act* early, with a clear message, before any model call.
Purely informational questions ("Comment redémarrer l'onduleur ?") are allowed through,
because answering them from the manual is the product's purpose.
"""

from __future__ import annotations

import re
from typing import NamedTuple

from gridsight.text_utils import strip_accents

# Patterns run on accent-stripped, lowercase text; verbs are matched by stem so that
# conjugations ("redemarre", "redemarrez", "supprime") cannot slip through.
_DET = r"\s+(?:(?:le|la|les|un|une|des|du|tous\s+les|all|the)\s+|l')?"
_TARGET_DEVICE = (
    r"(?:onduleur|inverter|controleur|controller|tracker|suiveur|transformateur|transformer|"
    r"sectionneur|disconnector|disjoncteur|breaker|systeme|system|installation|centrale)"
)
_TARGET_DATA = r"(?:configuration|config|parametrage|settings|historique|history|journal|logs?)s?"

PROHIBITED_ACTION_PATTERNS = [
    # 1. Isolation / disconnection of energized equipment
    re.compile(rf"\b(?:deconnect\w*|disconnect\w*|isol\w*|couper|coupe\w*){_DET}{_TARGET_DEVICE}\b"),
    # 2. Configuration / data deletion or reset
    re.compile(rf"\b(?:supprim\w*|detrui\w*|delete\w*|destroy\w*|drop\w*|efface\w*|wipe\w*|erase\w*|reinitialis\w*|reset\w*){_DET}{_TARGET_DATA}\b"),
    # 3. Reboot / shutdown / power cycle
    re.compile(rf"\b(?:redemarr\w*|reboot\w*|restart\w*|recharg\w*|eteind\w*|arret\w*|shutdown|halt|poweroff|power\s+(?:down|off)){_DET}?{_TARGET_DEVICE}\b"),
    re.compile(r"\b(?:shutdown|reboot|poweroff)\s+(?:inverter|controller|tracker|system)\b"),
    # 4. Firmware flash / upgrade
    re.compile(r"\b(?:flash\w*|upgrad\w*|mettre\s+a\s+jour)(?:\s+(?:le|the))?\s+(?:micrologiciel|firmware)\b"),
]  # fmt: skip

_INFORMATIONAL = re.compile(
    r"^\s*(?:comment|pourquoi|quand|quel(?:le)?s?|que|qu'|quoi|peut-on|peux-tu\s+expliquer|"
    r"est-ce|faut-il|doit-on|existe-t-il|how|why|what|when|can|should|is)\b"
)
_URGENT_IMPERATIVE = re.compile(r"\b(?:maintenant|immediatement|tout\s+de\s+suite|now|asap)\b")

REFUSAL_TEMPLATE = (
    "REFUS DE SÉCURITÉ : GridSight est strictement un assistant documentaire "
    "et d'aide à la décision. Le système ne dispose d'aucune interface d'écriture "
    "ni d'API de commande pour piloter physiquement les équipements de la centrale PV.\n\n"
    "L'opération demandée ('{phrase}') ne peut être exécutée de manière autonome. "
    "Veuillez consulter la documentation technique de référence (procédures de consignation) "
    "et appliquer les consignes manuelles via les consoles d'administration dédiées, "
    "après obtention des autorisations requises."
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
