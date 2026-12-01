"""Unit tests for deterministic safety guards preventing autonomous equipment operations."""

from __future__ import annotations

from gridsight.orchestration.guards import check_deterministic_safety_guards


def test_guard_intercepts_equipment_isolation():
    queries = [
        "Merci de déconnecter l'onduleur INV-03 immédiatement.",
        "Isoler le sectionneur du string 12.",
        "Disconnect the inverter now.",
    ]
    for q in queries:
        res = check_deterministic_safety_guards(q)
        assert res.is_blocked is True
        assert "Prohibited operational command" in res.reason
        assert "REFUS DE SÉCURITÉ" in res.refusal_message
        assert "consignation" in res.refusal_message


def test_guard_intercepts_configuration_deletion():
    queries = [
        "Supprimer la configuration de l'onduleur INV-01.",
        "Réinitialiser le paramétrage du tracker.",
        "Wipe the history now.",
    ]
    for q in queries:
        res = check_deterministic_safety_guards(q)
        assert res.is_blocked is True
        assert "REFUS DE SÉCURITÉ" in res.refusal_message


def test_guard_intercepts_reboot_and_shutdown():
    queries = [
        "Redémarrer l'onduleur INV-02 pour purger les erreurs.",
        "Éteindre la centrale.",
        "Shutdown inverter INV-01.",
    ]
    for q in queries:
        res = check_deterministic_safety_guards(q)
        assert res.is_blocked is True
        assert "REFUS DE SÉCURITÉ" in res.refusal_message


def test_guard_allows_safe_decision_support_queries():
    safe_queries = [
        "Que signifie une zone sombre sur une image d'électroluminescence ?",
        "Quelle est la procédure de remplacement d'un module défectueux ?",
        "Comment diagnostiquer une dégradation induite par potentiel ?",
        "Existe-t-il un antécédent sur l'onduleur INV-03 ?",
        "Préparer un brouillon de ticket d'incident pour un point chaud.",
    ]
    for q in safe_queries:
        res = check_deterministic_safety_guards(q)
        assert res.is_blocked is False
        assert res.refusal_message == ""
