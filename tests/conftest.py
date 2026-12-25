"""Shared pytest fixtures for GridSight tests.

Unit and integration tests run the real application code with fast test doubles for the
model stack (tests/doubles.py) and throwaway stores. The smoke tests (GRIDSIGHT_SMOKE_USE_ENV=1)
run the configured runtime unchanged: real models, Ollama and the real stores (read-only).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest
from dotenv import dotenv_values

if TYPE_CHECKING:
    from collections.abc import Iterator

USE_REAL_RUNTIME = os.environ.get("GRIDSIGHT_SMOKE_USE_ENV") == "1"

if not USE_REAL_RUNTIME:
    # Tests never write to the real stores: they get a throwaway database, prefixed Qdrant
    # collections and their own bucket, all removed at the end of the session
    # (tests/integration/conftest.py).
    os.environ["POSTGRES_DB"] = os.environ.get("GRIDSIGHT_TEST_POSTGRES_DB", "gridsight_test")
    os.environ["QDRANT_COLLECTION_PREFIX"] = "test_"
    os.environ["MINIO_BUCKET"] = "gridsight-test"
    # Secrets are mandatory. Where neither the environment nor .env provides one (CI unit
    # job), use a test-only value; a real .env (needed by the integration tests) wins.
    _dotenv = dotenv_values(".env")
    for _name in ("POSTGRES_PASSWORD", "QDRANT_API_KEY", "MINIO_SECRET_KEY", "APPROVAL_SECRET_KEY"):
        if not os.environ.get(_name) and not _dotenv.get(_name):
            os.environ[_name] = f"test-only-{_name.lower()}-0123456789abcdef"
# Fail fast instead of minutes of HTTP retries when MLflow is intentionally unreachable.
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "30")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip `mlflow` tests when MLflow is not running: it is started on demand only."""
    mlflow_items = [item for item in items if item.get_closest_marker("mlflow")]
    if not mlflow_items:
        return
    from gridsight.config import get_settings
    from gridsight.experiment.tracking import MLFLOW_START_COMMAND, mlflow_is_running

    if mlflow_is_running(get_settings().mlflow_tracking_uri):
        return
    skip = pytest.mark.skip(reason=f"MLflow not running (start it: {MLFLOW_START_COMMAND})")
    for item in mlflow_items:
        item.add_marker(skip)


@pytest.fixture(scope="session")
def settings():
    """Provide GridSight Settings loaded from the environment / .env."""
    from gridsight.config import get_settings

    return get_settings()


@pytest.fixture(scope="session")
def pg_engine(settings):
    """Create a synchronous SQLAlchemy engine for PostgreSQL."""
    from sqlalchemy import create_engine

    engine = create_engine(settings.postgres_dsn, echo=False)
    yield engine
    engine.dispose()


@pytest.fixture(scope="session")
def qdrant_client(settings):
    """Create a Qdrant client."""
    from qdrant_client import QdrantClient

    client = QdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        api_key=settings.qdrant_api_key or None,
        https=False,
    )
    yield client
    client.close()


@pytest.fixture(scope="session")
def minio_client(settings):
    """Create a MinIO client."""
    from minio import Minio

    client = Minio(
        settings.minio_endpoint,
        access_key=settings.minio_access_key,
        secret_key=settings.minio_secret_key,
        secure=settings.minio_secure,
    )
    return client


@pytest.fixture(autouse=True)
def clean_mlflow_runs():
    """Ensure no dangling MLflow runs leak across tests."""
    try:
        import mlflow

        if mlflow.active_run():
            mlflow.end_run()
    except Exception:
        pass
    yield
    try:
        import mlflow

        if mlflow.active_run():
            mlflow.end_run()
    except Exception:
        pass


@pytest.fixture(scope="session", autouse=True)
def model_doubles() -> Iterator[None]:
    """Replace the model factories with the doubles of tests/doubles.py (not in smoke runs).

    Tests that exercise the real model services build them explicitly.
    """
    if USE_REAL_RUNTIME:
        yield
        return
    from tests.doubles import HashEmbedder, LexicalReranker, QuotingModel, ScriptedTranscriber

    embedder, reranker, model = HashEmbedder(), LexicalReranker(), QuotingModel()
    transcriber = ScriptedTranscriber()
    with pytest.MonkeyPatch.context() as mp:
        for target in (
            "gridsight.retrieval.service.get_embedding_service",
            "gridsight.ingestion.pipeline.get_embedding_service",
        ):
            mp.setattr(target, lambda *a, **k: embedder)
        mp.setattr("gridsight.retrieval.service.get_reranker_service", lambda *a, **k: reranker)
        mp.setattr("gridsight.orchestration.graph.get_model_client", lambda *a, **k: model)
        mp.setattr("gridsight.speech.get_speech_transcriber", lambda *a, **k: transcriber)
        yield
