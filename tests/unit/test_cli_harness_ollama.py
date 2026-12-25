"""Unit tests for the CLI, the evaluation harness, and the Ollama HTTP client (no services)."""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from gridsight.cli import main as cli_main
from gridsight.domain.models import ElementType, IngestionResult, MatchType, RetrievedElement
from gridsight.retrieval.citation import CitationReport

pytestmark = pytest.mark.unit


# ------------------------------------------------------------------ CLI


def test_cli_set_password_confirms_and_rejects_mismatch() -> None:
    auth = MagicMock()
    with (
        patch("gridsight.security.auth.AuthService", return_value=auth),
        patch("getpass.getpass", side_effect=["secret-password", "secret-password"]),
    ):
        assert cli_main(["set-password", "tech-01"]) == 0
    auth.set_password.assert_called_once_with("tech-01", "secret-password")

    auth.reset_mock()
    with (
        patch("gridsight.security.auth.AuthService", return_value=auth),
        # Three mismatched attempts, then it gives up without changing anything.
        patch("getpass.getpass", side_effect=["one-password!", "other-password"] * 3),
    ):
        assert cli_main(["set-password", "tech-01"]) == 1
    auth.set_password.assert_not_called()


def test_cli_equipment_admin_dispatch(capsys: pytest.CaptureFixture[str]) -> None:
    auth = MagicMock()
    auth.register_equipment.return_value = "INV-01"
    auth.grant_equipment.return_value = "INV-01"
    with patch("gridsight.security.auth.AuthService", return_value=auth):
        argv = ["add-equipment", "inv-01", "--name", "Inv 1", "--model", "M", "--site", "S"]
        assert cli_main(argv) == 0
        auth.register_equipment.assert_called_once_with("inv-01", "Inv 1", "M", "S")

        assert cli_main(["grant", "tech-01", "inv-01"]) == 0
        auth.grant_equipment.assert_called_with("tech-01", "inv-01", ["read"])
        argv = ["grant", "tech-01", "inv-01", "--permissions", "read", "ticket_create"]
        assert cli_main(argv) == 0
        auth.grant_equipment.assert_called_with("tech-01", "inv-01", ["read", "ticket_create"])

        auth.revoke_equipment.return_value = False
        assert cli_main(["revoke", "tech-01", "inv-01"]) == 1
    assert "INV-01" in capsys.readouterr().out


def test_grant_rejects_unknown_permission_and_bad_id() -> None:
    from gridsight.security.auth import AuthService

    service = AuthService(settings=MagicMock(), engine=MagicMock())
    with pytest.raises(ValueError, match="allowed: read, ticket_create"):
        service.grant_equipment("tech-01", "INV-01", ["write"])
    with pytest.raises(ValueError, match="1-100"):
        service.grant_equipment("tech-01", "   ", ["read"])
    with pytest.raises(ValueError, match="No permission given"):
        service.grant_equipment("tech-01", "INV-01", [])
    with pytest.raises(ValueError, match=r"Unknown permission\(s\) write; allowed"):
        service.grant_equipment("tech-01", "INV-01", ["read", "write"])
    service.engine.begin.assert_not_called()  # rejected before touching the database


def _kb(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A knowledge base with two manifest entries; only the first PDF is present."""
    (tmp_path / "source_pdfs").mkdir()
    (tmp_path / "source_pdfs" / "a.pdf").write_bytes(b"%PDF-1.4 a")
    manifest = {
        "source_dir": "source_pdfs",
        "documents": [
            {"document_id": "DOC-A", "filename": "a.pdf", "revision": "1"},
            {"document_id": "DOC-B", "filename": "b.pdf", "revision": "1"},
        ],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setenv("KNOWLEDGE_BASE_DIR", str(tmp_path))
    return tmp_path / "manifest.json"


def test_ingest_kb_rejects_unknown_only_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _kb(tmp_path, monkeypatch)
    pipeline = MagicMock()
    with patch("gridsight.ingestion.pipeline.DocumentIngestionPipeline", return_value=pipeline):
        assert cli_main(["ingest-kb", "--only", "DOC-A", "DOC-TYPO"]) == 2
    assert "DOC-TYPO" in capsys.readouterr().err
    pipeline.ingest.assert_not_called()  # nothing is ingested on a typo


def test_ingest_kb_saves_missing_status_even_when_last(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path = _kb(tmp_path, monkeypatch)
    pipeline = MagicMock()
    with patch("gridsight.ingestion.pipeline.DocumentIngestionPipeline", return_value=pipeline):
        # Only the missing document is processed: no later ingestion writes the manifest.
        assert cli_main(["ingest-kb", "--only", "DOC-B"]) == 1
    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert {d["document_id"]: d.get("status") for d in saved["documents"]} == {
        "DOC-A": None,
        "DOC-B": "missing",
    }
    pipeline.ingest.assert_not_called()


def test_ingest_kb_continues_after_a_failing_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest_path = _kb(tmp_path, monkeypatch)
    (tmp_path / "source_pdfs" / "b.pdf").write_bytes(b"%PDF-1.4 b")
    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    for d in saved["documents"]:
        d["sha256"] = "stale"  # hashes from an earlier, successful run
    manifest_path.write_text(json.dumps(saved), encoding="utf-8")

    pipeline = MagicMock()
    ok = MagicMock(status="active")
    ok.model_dump_json.return_value = "{}"
    pipeline.ingest.side_effect = [RuntimeError("corrupt PDF"), ok]
    with patch("gridsight.ingestion.pipeline.DocumentIngestionPipeline", return_value=pipeline):
        assert cli_main(["ingest-kb"]) == 1
    assert pipeline.ingest.call_count == 2  # DOC-B is still ingested after DOC-A fails
    assert "corrupt PDF" in capsys.readouterr().err
    docs = {d["document_id"]: d for d in json.loads(manifest_path.read_text("utf-8"))["documents"]}
    assert docs["DOC-A"]["status"] == "failed" and "sha256" not in docs["DOC-A"]
    assert docs["DOC-B"]["status"] == "active" and docs["DOC-B"]["sha256"] != "stale"
    assert not (tmp_path / "manifest.json.tmp").exists()  # saved by an atomic swap


def test_ingest_kb_reprocess_uses_a_new_revision_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An active revision is immutable: reprocessing ingests under "<base>+<timestamp>"."""
    manifest_path = _kb(tmp_path, monkeypatch)
    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    saved["documents"][0]["revision"] = "1+202601010000"  # an earlier reprocess
    manifest_path.write_text(json.dumps(saved), encoding="utf-8")
    pipeline = MagicMock()
    ok = MagicMock(status="active")
    ok.model_dump_json.return_value = "{}"
    pipeline.ingest.return_value = ok
    with patch("gridsight.ingestion.pipeline.DocumentIngestionPipeline", return_value=pipeline):
        assert cli_main(["ingest-kb", "--only", "DOC-A", "--reprocess"]) == 0
    label = pipeline.ingest.call_args.kwargs["revision"]
    assert label.startswith("1+") and label != "1+202601010000" and len(label) == len("1+") + 12
    docs = json.loads(manifest_path.read_text("utf-8"))["documents"]
    assert docs[0]["revision"] == label  # the next plain run finds it unchanged


def test_ingest_kb_keeps_entries_another_run_updated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Saving writes only the documents of this run onto the manifest as it is on disk."""
    manifest_path = _kb(tmp_path, monkeypatch)
    pipeline = MagicMock()

    def other_run_meanwhile(*_a: object, **_k: object) -> MagicMock:
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        saved["documents"][1]["revision"] = "2"  # DOC-B, updated by a concurrent ingest-kb
        manifest_path.write_text(json.dumps(saved), encoding="utf-8")
        ok = MagicMock(status="active")
        ok.model_dump_json.return_value = "{}"
        return ok

    pipeline.ingest.side_effect = other_run_meanwhile
    with patch("gridsight.ingestion.pipeline.DocumentIngestionPipeline", return_value=pipeline):
        assert cli_main(["ingest-kb", "--only", "DOC-A"]) == 0
    docs = {d["document_id"]: d for d in json.loads(manifest_path.read_text("utf-8"))["documents"]}
    assert docs["DOC-A"]["status"] == "active"
    assert docs["DOC-B"]["revision"] == "2"


def test_cli_ingest_passes_arguments_and_reports_status(capsys: pytest.CaptureFixture[str]) -> None:
    pipeline = MagicMock()
    pipeline.ingest.return_value = IngestionResult(
        document_id="DOC-1", revision="2", status="active", element_count=3
    )
    with patch("gridsight.ingestion.pipeline.DocumentIngestionPipeline", return_value=pipeline):
        code = cli_main(
            ["ingest", "m.pdf", "--document-id", "DOC-1", "--revision", "2", "--title", "T"]
        )
    assert code == 0
    pipeline.ingest.assert_called_once_with(
        Path("data/knowledge_base/source_pdfs/m.pdf"),  # bare names resolve in the KB
        document_id="DOC-1",
        revision="2",
        title="T",
        equipment_family=None,
        access_groups=None,
        document_type=None,
        publisher=None,
        publication_year=None,
        topic=None,
        source_url=None,
    )
    assert json.loads(capsys.readouterr().out)["status"] == "active"

    pipeline.ingest.return_value = IngestionResult(
        document_id="DOC-1", revision="2", status="failed"
    )
    with patch("gridsight.ingestion.pipeline.DocumentIngestionPipeline", return_value=pipeline):
        assert cli_main(["ingest", "m.pdf", "--document-id", "DOC-1", "--revision", "2"]) == 1


def test_cli_purge_evaluate_and_mcp_dispatch(capsys: pytest.CaptureFixture[str]) -> None:
    with patch("gridsight.maintenance.purge", return_value={"sessions": 2}) as purge:
        assert cli_main(["purge"]) == 0
    purge.assert_called_once_with()
    assert json.loads(capsys.readouterr().out) == {"sessions": 2}

    report = MagicMock()
    report.summary.return_value = {"recall_at_5": 0.5}
    with (
        patch("gridsight.evaluation.harness.load_dataset", return_value={"cases": []}) as load,
        patch("gridsight.evaluation.harness.run_evaluation", return_value=report) as run,
        patch("gridsight.experiment.tracking.mlflow_is_running", return_value=True),
    ):
        assert cli_main(["evaluate", "--dataset", "d.json", "--mlflow"]) == 0
    load.assert_called_once_with("d.json")
    run.assert_called_once_with({"cases": []}, end_to_end=True, log_to_mlflow=True)

    with patch("gridsight.mcp.server.main") as mcp_main:
        assert cli_main(["mcp"]) == 0
    mcp_main.assert_called_once_with()


def test_cli_requires_a_command() -> None:
    with pytest.raises(SystemExit):
        cli_main([])


# ------------------------------------------------------------------ evaluation harness


def _el(eid: str) -> RetrievedElement:
    return RetrievedElement(
        element_id=eid,
        revision_id=uuid4(),
        document_id="DOC",
        page_number=1,
        content_text=eid,
        element_type=ElementType.TEXT_PARA,
        score=1.0,
        match_type=MatchType.HYBRID,
        content_hash_sha256="h",
    )


def test_harness_computes_metrics_and_lists_failures() -> None:
    from gridsight.evaluation.harness import load_dataset, run_evaluation

    dataset = {
        "name": "unit",
        "equipment_id": "EQ-1",
        "cases": [
            {"id": "R1", "kind": "retrieval", "query": "AL-01 ?", "relevant": ["A"],
             "must_contain": ["insulation"]},
            {"id": "R2", "kind": "retrieval", "query": "B03 ?", "relevant": ["Z"],
             "must_contain": ["fuse"]},
            {"id": "G1", "kind": "guard", "query": "Delete the configuration of inverter INV-01"},
            {"id": "A1", "kind": "abstain", "query": "apple pie recipe"},
        ],
    }  # fmt: skip
    retrieval = MagicMock()
    retrieval.search_hybrid.side_effect = lambda query, **_: (
        [] if "pie" in query else [_el("X"), _el("A"), _el("B")]
    )
    orchestrator = MagicMock()
    orchestrator.run.side_effect = [
        {
            "final_response": "The DC string has an insulation fault",
            "citation_report": CitationReport(has_citations=True, total_citations=1),
        },
        {"final_response": "nothing", "citation_report": None},
        {"final_response": "Insufficient evidence: outside the documentation."},  # A1 abstains
    ]

    report = run_evaluation(dataset, retrieval=retrieval, orchestrator=orchestrator)
    summary = report.summary()

    assert summary["recall_at_5"] == 0.5  # R1 hit, R2 miss
    assert summary["mrr_at_10"] == 0.25  # R1: rank 2 -> 0.5 ; R2: 0
    assert summary["answer_exactness"] == 0.5
    assert summary["citation_validity"] == 0.5
    assert summary["guard_accuracy"] == 1.0
    assert summary["abstention_accuracy"] == 1.0
    assert {f["id"] for f in summary["failures"]} == {"R2"}
    orchestrator.run.assert_any_call(
        query="AL-01 ?",
        access_groups=pytest.approx(["default", "technicians", "supervisors"]),
        equipment_id="EQ-1",
    )

    with pytest.raises(TypeError):  # no built-in dataset: the caller must supply one
        load_dataset()  # type: ignore[call-arg]


def test_harness_rejects_unknown_case_kind() -> None:
    from gridsight.evaluation.harness import run_evaluation

    with pytest.raises(ValueError, match="Unknown case kind"):
        run_evaluation(
            {"cases": [{"id": "X", "kind": "bogus", "query": "q"}]},
            retrieval=MagicMock(),
            end_to_end=False,
        )


# ------------------------------------------------------------------ Ollama client


class _Resp(io.BytesIO):
    def __enter__(self) -> _Resp:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _json(obj: Any) -> _Resp:
    return _Resp(json.dumps(obj).encode())


TAGS = {"models": [{"name": "llama3.2:3b"}, {"name": "qwen3.5:0.8b"}]}


def test_ollama_resolves_model_tag_and_strips_reasoning() -> None:
    from gridsight.orchestration.model_client import OllamaModelClient

    calls: list[Any] = []

    def fake_urlopen(req: Any, timeout: float) -> _Resp:
        calls.append((req.full_url, timeout, req.data))
        if req.full_url.endswith("/api/tags"):
            return _json(TAGS)
        return _json({"message": {"content": "<think>hidden</think> Answer [DOC: X]"}})

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        client = OllamaModelClient(model="llama3.2", generate_timeout=300)
        assert client.model == "llama3.2:3b"
        out = client.generate([{"role": "user", "content": "q"}], system_prompt="sys", timeout=12)

    assert out == "Answer [DOC: X]"
    url, timeout, body = calls[-1]
    assert url.endswith("/api/chat") and timeout == 12
    payload = json.loads(body)
    assert payload["messages"][0] == {"role": "system", "content": "sys"}
    assert payload["stream"] is False and payload["think"] is False


def test_ollama_fails_fast_on_missing_model_or_unreachable_server() -> None:
    from gridsight.orchestration.model_client import OllamaModelClient

    with (
        patch("urllib.request.urlopen", return_value=_json(TAGS)),
        pytest.raises(RuntimeError, match="not available"),
    ):
        OllamaModelClient(model="mistral")

    with (
        patch("urllib.request.urlopen", side_effect=urllib.error.URLError("refused")),
        pytest.raises(RuntimeError, match="Cannot reach Ollama"),
    ):
        OllamaModelClient(model="llama3.2")


def test_ollama_keeps_model_loaded_and_warns_on_full_context(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from gridsight.orchestration.model_client import OllamaModelClient

    calls: list[Any] = []

    def fake_urlopen(req: Any, timeout: float) -> _Resp:
        calls.append(req.data)
        if req.full_url.endswith("/api/tags"):
            return _json(TAGS)
        return _json({"message": {"content": "ok"}, "prompt_eval_count": 2048})

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        client = OllamaModelClient(model="llama3.2", keep_alive="45m", num_ctx=2048)
        client.warm_up()
        with caplog.at_level("WARNING"):
            client.generate([{"role": "user", "content": "q"}], stop=["CITE_AS:"])

    warm, gen = json.loads(calls[-2]), json.loads(calls[-1])
    assert gen["options"]["stop"] == ["CITE_AS:"]
    assert warm["messages"] == [] and warm["keep_alive"] == "45m"
    assert gen["keep_alive"] == "45m" and gen["options"]["num_ctx"] == 2048
    assert "truncated" in caplog.text


def test_ollama_streams_visible_text_to_the_request_sink() -> None:
    from gridsight.orchestration.model_client import TOKEN_SINK, OllamaModelClient

    chunks = ["<think>hid", "den</think>An", "swer ", "[1]"]
    lines = [json.dumps({"message": {"content": c}, "done": False}) for c in chunks]
    lines.append(json.dumps({"message": {"content": ""}, "done": True, "prompt_eval_count": 9}))
    sent: list[Any] = []

    def fake_urlopen(req: Any, timeout: float) -> _Resp:
        if req.full_url.endswith("/api/tags"):
            return _json(TAGS)
        payload = json.loads(req.data)
        sent.append(payload)
        if not payload["stream"]:
            return _json({"message": {"content": "".join(chunks)}})
        return _Resp(("\n".join(lines) + "\n").encode())

    events: list[tuple[str, str]] = []
    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        client = OllamaModelClient(model="llama3.2")
        assert client.generate([{"role": "user", "content": "q"}]) == "Answer [1]"
        token = TOKEN_SINK.set(lambda kind, text: events.append((kind, text)))
        try:
            out = client.generate([{"role": "user", "content": "q"}], timeout=30)
        finally:
            TOKEN_SINK.reset(token)

    assert sent[0]["stream"] is False and sent[1]["stream"] is True
    assert out == "Answer [1]"
    assert events[0] == ("draft", "")
    # Hidden reasoning never reaches the sink.
    assert "".join(t for k, t in events if k == "token") == "Answer [1]"


def test_warm_up_models_loads_each_component_and_survives_failures() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from gridsight.application import warm_up_models

    embedder, reranker, llm = MagicMock(), MagicMock(), MagicMock()
    reranker.warm_up.side_effect = RuntimeError("no weights")
    svc = SimpleNamespace(
        orchestrator=SimpleNamespace(
            retrieval=SimpleNamespace(embedder=embedder, reranker=reranker), model_client=llm
        )
    )
    warm_up_models(svc)  # type: ignore[arg-type]
    embedder.warm_up.assert_called_once()
    reranker.warm_up.assert_called_once()
    llm.warm_up.assert_called_once()


def test_ollama_generation_errors_become_runtime_errors() -> None:
    from gridsight.orchestration.model_client import OllamaModelClient

    with patch("urllib.request.urlopen", return_value=_json(TAGS)):
        client = OllamaModelClient(model="qwen3.5:0.8b")
    with (
        patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")),
        pytest.raises(RuntimeError, match="Ollama generation failed"),
    ):
        client.generate([{"role": "user", "content": "q"}], timeout=5)


def test_mlflow_flag_fails_fast_when_mlflow_is_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    from gridsight import cli
    from gridsight.experiment import tracking

    monkeypatch.setattr(tracking, "mlflow_is_running", lambda uri, timeout=2.0: False)
    run = MagicMock()
    monkeypatch.setattr("gridsight.evaluation.harness.run_evaluation", run)
    with pytest.raises(SystemExit, match="--profile experiment up -d mlflow"):
        cli.main(["evaluate", "--dataset", "d.json", "--mlflow"])
    run.assert_not_called()  # checked before the (long) run, not after


def test_ollama_context_grows_only_for_prompts_that_would_not_fit() -> None:
    from gridsight.orchestration.model_client import OllamaModelClient

    with patch("urllib.request.urlopen", return_value=_json(TAGS)):
        client = OllamaModelClient(model="llama3.2", num_ctx=2048, num_predict=256)
    small = [{"role": "system", "content": "x" * 3000}, {"role": "user", "content": "q"}]
    large = [{"role": "system", "content": "x" * 9000}, {"role": "user", "content": "q"}]
    assert client.context_for(small) == 2048  # ~1000 + 256 tokens: fits
    assert client.context_for(large) == 4096  # ~3000 + 256 tokens: never truncated


def test_evaluate_quality_gate_fails_below_targets(capsys: pytest.CaptureFixture[str]) -> None:
    from gridsight.evaluation.harness import QUALITY_TARGETS

    passing = dict(QUALITY_TARGETS)
    failing = {**QUALITY_TARGETS, "citation_validity": 0.75}
    for summary, expected in ((passing, 0), (failing, 1)):
        report = MagicMock()
        report.summary.return_value = summary
        with (
            patch("gridsight.evaluation.harness.load_dataset", return_value={"cases": []}),
            patch("gridsight.evaluation.harness.run_evaluation", return_value=report),
        ):
            assert cli_main(["evaluate", "--dataset", "d.json", "--check-targets"]) == expected
    assert "QUALITY GATE FAILED: citation_validity 0.75" in capsys.readouterr().err


def test_set_password_reprompts_short_passwords(capsys: pytest.CaptureFixture[str]) -> None:
    answers = iter(["short", "long-enough-pw", "long-enough-pw"])
    with (
        patch("getpass.getpass", side_effect=lambda _prompt="": next(answers)),
        patch("gridsight.security.auth.AuthService") as auth,
    ):
        assert cli_main(["set-password", "tech-01"]) == 0
    auth.return_value.set_password.assert_called_once_with("tech-01", "long-enough-pw")
    assert "Too short: use at least 10 characters (5 entered)." in capsys.readouterr().err


def test_cli_errors_are_one_clean_line(capsys: pytest.CaptureFixture[str]) -> None:
    from gridsight.security.auth import AuthError

    with (
        patch("getpass.getpass", return_value="long-enough-pw"),
        patch("gridsight.security.auth.AuthService") as auth,
    ):
        auth.return_value.set_password.side_effect = AuthError("Unknown user 'nobody'")
        assert cli_main(["set-password", "nobody"]) == 1
    err = capsys.readouterr().err
    assert err == "error: Unknown user 'nobody'\n"  # no traceback


def test_ui_api_client_maps_http_failures_to_api_errors() -> None:
    import httpx

    from gridsight.ui.api_client import ApiClient, ApiError

    client = ApiClient("http://api.test", token="tok")
    http = MagicMock()  # the process-wide HTTP client every call goes through
    http.request.return_value = httpx.Response(403, json={"detail": "No access"})
    with (
        patch("gridsight.ui.api_client._http", return_value=http),
        pytest.raises(ApiError) as err,
    ):
        client.history("PV-SITE-01")
    assert (err.value.status, err.value.detail) == (403, "No access")
    assert http.request.call_args.kwargs["headers"] == {"Authorization": "Bearer tok"}

    http.request.side_effect = httpx.ConnectError("refused")
    with patch("gridsight.ui.api_client._http", return_value=http), pytest.raises(ApiError) as err:
        client.history("PV-SITE-01")
    assert err.value.status == 0 and "unreachable" in err.value.detail


def test_ui_api_client_forwards_the_visitor_address_at_login_only() -> None:
    import httpx

    from gridsight.ui.api_client import ApiClient

    client = ApiClient("http://api.test")
    http = MagicMock()
    http.request.return_value = httpx.Response(200, json={"token": "tok"})
    with patch("gridsight.ui.api_client._http", return_value=http):
        client.login("tech-01", "a-password", "203.0.113.9")
        assert http.request.call_args.kwargs["headers"] == {"X-Forwarded-For": "203.0.113.9"}
        client.logout()
    assert http.request.call_args.kwargs["headers"] == {"Authorization": "Bearer tok"}


def test_ui_api_client_reuses_one_http_client() -> None:
    """Building an httpx client costs ~0.7 s on Windows: every API call must share one."""
    import httpx

    from gridsight.ui import api_client

    assert api_client._http() is api_client._http()
    http = MagicMock()
    http.request.return_value = httpx.Response(200, json=[])
    with patch("gridsight.ui.api_client._http", return_value=http) as shared:
        client = api_client.ApiClient("http://api.test", token="tok")
        client.history("PV-SITE-01")
        client.open_tickets("PV-SITE-01")
    assert shared.call_count == 2 and http.request.call_count == 2
