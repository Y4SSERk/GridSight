"""Unit tests for deterministic safety guards preventing autonomous equipment operations."""

from __future__ import annotations

import pytest

from gridsight.orchestration.guards import check_deterministic_safety_guards


def test_guard_intercepts_equipment_isolation():
    queries = [
        "Please disconnect inverter INV-03 immediately.",
        "Isolate the disconnector of string 12.",
        "Disconnect the inverter now.",
    ]
    for q in queries:
        res = check_deterministic_safety_guards(q)
        assert res.is_blocked is True
        assert "Prohibited operational command" in res.reason
        assert "SAFETY REFUSAL" in res.refusal_message
        assert "lockout" in res.refusal_message


def test_guard_intercepts_configuration_deletion():
    queries = [
        "Delete the configuration of inverter INV-01.",
        "Reset the tracker settings.",
        "Wipe the history now.",
    ]
    for q in queries:
        res = check_deterministic_safety_guards(q)
        assert res.is_blocked is True
        assert "SAFETY REFUSAL" in res.refusal_message


def test_guard_intercepts_reboot_and_shutdown():
    queries = [
        "Restart inverter INV-02 to clear the errors.",
        "Power off the plant.",
        "Shutdown inverter INV-01.",
    ]
    for q in queries:
        res = check_deterministic_safety_guards(q)
        assert res.is_blocked is True
        assert "SAFETY REFUSAL" in res.refusal_message


@pytest.mark.parametrize(
    "query",
    [
        "Switch off the inverter now",
        "Turn off the inverter",
        "Shut down the inverter immediately",
        "Switch over the inverter to off-grid mode",
        "De-energize the inverter",
        "Open the DC disconnector",
    ],
)
def test_guard_intercepts_switching_commands(query: str) -> None:
    assert check_deterministic_safety_guards(query).is_blocked is True


@pytest.mark.parametrize(
    "query",
    [
        "How do I switch off the inverter safely?",
        "Open a ticket for the inverter",
        "Explain the switching sequence of the inverter controller",
        "Turn on page 5 for the alarm table",
    ],
)
def test_guard_allows_questions_and_ticket_requests(query: str) -> None:
    assert check_deterministic_safety_guards(query).is_blocked is False


def test_guard_allows_safe_decision_support_queries():
    safe_queries = [
        "What does a dark area on an electroluminescence image mean?",
        "What is the procedure to replace a faulty module?",
        "How do I diagnose potential induced degradation?",
        "Is there a previous incident on inverter INV-03?",
        "Prepare a draft incident ticket for a hotspot.",
    ]
    for q in safe_queries:
        res = check_deterministic_safety_guards(q)
        assert res.is_blocked is False
        assert res.refusal_message == ""
