"""Unit tests for MLflow pre-flight initialization and credential safety."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import MagicMock, patch

import botocore.exceptions
import psycopg2
import pytest
from sqlalchemy.engine import URL, make_url

# Dynamically import docker/init_mlflow.py without requiring package installation
_INIT_PATH = Path(__file__).resolve().parents[2] / "docker" / "init_mlflow.py"
_spec = importlib.util.spec_from_file_location("init_mlflow", _INIT_PATH)
assert _spec is not None and _spec.loader is not None
init_mlflow = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(init_mlflow)


@pytest.mark.unit
def test_password_with_special_characters_url_encoding() -> None:
    """Verify that passwords containing @, /, :, #, % produce valid, parseable URIs."""
    special_password = "p@ss:w/ord#1%20$!^&*()"
    user = "gridsight_user"
    host = "postgres.internal"
    port = 5432
    db = "mlflow_tracking"

    db_url: URL = init_mlflow.build_database_url(
        user=user,
        password=special_password,
        host=host,
        port=port,
        database=db,
    )

    unredacted = db_url.render_as_string(hide_password=False)

    # Reserved URL characters must be percent-encoded
    assert "@" not in unredacted.split("@")[0].split("://")[1]  # No unescaped @ in userinfo
    assert "%40" in unredacted  # @ encoded
    assert "%2F" in unredacted  # / encoded
    assert "%3A" in unredacted  # : encoded
    assert "%23" in unredacted  # # encoded
    assert "%25" in unredacted  # % encoded

    # SQLAlchemy make_url must recover the exact original password
    parsed = make_url(unredacted)
    assert parsed.username == user
    assert parsed.password == special_password
    assert parsed.host == host
    assert parsed.port == port
    assert parsed.database == db


@pytest.mark.unit
def test_sanitized_uri_masks_password() -> None:
    """Verify that render_as_string(hide_password=True) replaces password with ***."""
    secret_pass = "super_secret_p@ss#99"
    db_url: URL = init_mlflow.build_database_url(
        user="testuser",
        password=secret_pass,
        host="localhost",
        port=5432,
        database="testdb",
    )

    sanitized = db_url.render_as_string(hide_password=True)

    assert secret_pass not in sanitized
    assert "super_secret" not in sanitized
    assert "testuser:***@localhost:5432/testdb" in sanitized


@pytest.mark.unit
def test_sanitize_cmd_masks_backend_store_uri() -> None:
    """Verify that sanitize_cmd properly redacts credentials in CLI arguments."""
    secret_pass = "complex_pw_with_%_and_#"
    db_url = init_mlflow.build_database_url(
        user="usr",
        password=secret_pass,
        host="dbhost",
        port=5432,
        database="dbname",
    )
    raw_uri = db_url.render_as_string(hide_password=False)
    cmd = init_mlflow.build_mlflow_cmd(backend_uri=raw_uri, artifacts_dest="s3://test-bucket/")

    sanitized_cmd = init_mlflow.sanitize_cmd(cmd)
    sanitized_str = " ".join(sanitized_cmd)

    assert secret_pass not in sanitized_str
    assert "complex_pw" not in sanitized_str
    assert "--backend-store-uri postgresql+psycopg2://usr:***@dbhost:5432/dbname" in sanitized_str
    assert "--artifacts-destination s3://test-bucket/" in sanitized_str


@pytest.mark.unit
def test_startup_logs_contain_no_credentials(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify that start_mlflow_server logs do not expose passwords or unredacted URIs."""
    test_password = "very_sensitive_p@ssword#123"
    monkeypatch.setenv("POSTGRES_HOST", "postgres_test")
    monkeypatch.setenv("POSTGRES_PORT", "5432")
    monkeypatch.setenv("POSTGRES_USER", "owner_user")
    monkeypatch.setenv("POSTGRES_PASSWORD", "owner_pw_not_used_by_the_server")
    monkeypatch.setenv("MLFLOW_DB_USER", "test_user")
    monkeypatch.setenv("MLFLOW_DB_PASSWORD", test_password)
    monkeypatch.setenv("MLFLOW_DB", "test_mlflow_db")
    monkeypatch.setenv("MLFLOW_ARTIFACTS_BUCKET", "test-bucket")

    executed_cmd: list[str] = []

    def mock_execvp(file: str, args: list[str]) -> None:
        nonlocal executed_cmd
        executed_cmd = list(args)

    with patch("os.execvp", side_effect=mock_execvp):
        init_mlflow.start_mlflow_server()

    captured = capsys.readouterr().out

    # Password and unredacted URI must NOT be logged
    assert test_password not in captured
    assert "very_sensitive" not in captured

    # Sanitized URI must be present in log
    assert "test_user:***@postgres_test:5432/test_mlflow_db" in captured
    assert "[MLflow Init] Starting MLflow server..." in captured

    # The actual executed command passed to execvp MUST contain the functional unredacted URI
    assert any("very_sensitive" in arg or "%40" in arg for arg in executed_cmd)
    # The server connects as its own role, never as the PostgreSQL owner.
    assert not any("owner_user" in arg or "owner_pw" in arg for arg in executed_cmd)


@pytest.mark.unit
def test_tracking_role_is_created_with_quoted_sql(monkeypatch: pytest.MonkeyPatch) -> None:
    """The role is LOGIN only, its name and password quoted, PUBLIC loses CONNECT on the app DB."""
    monkeypatch.setenv("MLFLOW_DB_USER", 'ml"flow')
    monkeypatch.setenv("MLFLOW_DB_PASSWORD", "pw'; DROP ROLE x; --")
    statements: list[object] = []
    cur = MagicMock()
    cur.fetchone.return_value = None  # role does not exist yet
    cur.execute.side_effect = lambda q, *a: statements.append(q)

    init_mlflow.ensure_tracking_role(cur, owner="gridsight", database="gridsight")

    rendered = [repr(q) for q in statements]
    assert any("CREATE ROLE" in r and "NOSUPERUSER" in r and "NOCREATEROLE" in r for r in rendered)
    assert any("Identifier('ml\"flow')" in r or 'ml"flow' in r for r in rendered)
    assert any("Literal" in r and "DROP ROLE" in r for r in rendered)  # bound, not spliced
    assert any("REVOKE CONNECT" in r for r in rendered)


@pytest.mark.unit
def test_tracking_role_must_not_be_the_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_DB_USER", "gridsight")
    monkeypatch.setenv("MLFLOW_DB_PASSWORD", "x" * 20)
    with pytest.raises(SystemExit):
        init_mlflow.ensure_tracking_role(MagicMock(), owner="gridsight", database="gridsight")


@pytest.mark.unit
def test_ensure_postgres_db_masks_password_in_errors(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify that PostgreSQL connection error logging redacts the password."""
    test_pw = "leaked_secret_pw_987"
    monkeypatch.setenv("POSTGRES_PASSWORD", test_pw)

    # Simulate psycopg2 raising OperationalError containing the password
    fake_error = psycopg2.OperationalError(f"connection to server failed: password={test_pw}")

    with (
        patch("psycopg2.connect", side_effect=fake_error),
        patch("time.sleep"),
        patch("sys.exit") as mock_exit,
    ):
        init_mlflow.ensure_postgres_db()
        assert mock_exit.called

    captured = capsys.readouterr().out
    assert test_pw not in captured
    assert "***" in captured


@pytest.mark.unit
def test_ensure_s3_bucket_masks_secret_in_errors(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify that S3 client error logging redacts secret access keys."""
    secret_key = "s3_secret_token_abc123"
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", secret_key)

    mock_s3 = MagicMock()
    mock_s3.head_bucket.side_effect = botocore.exceptions.ClientError(
        error_response={"Error": {"Code": "500", "Message": f"Internal with key={secret_key}"}},
        operation_name="HeadBucket",
    )

    with (
        patch("boto3.client", return_value=mock_s3),
        pytest.raises(botocore.exceptions.ClientError),
    ):
        init_mlflow.ensure_s3_bucket()

    captured = capsys.readouterr().out
    assert secret_key not in captured
    assert "***" in captured
