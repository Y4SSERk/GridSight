"""Integration-test isolation: every session runs on throwaway stores that are removed afterwards.

tests/conftest.py points the settings at a dedicated PostgreSQL database (``gridsight_test``),
``test_``-prefixed Qdrant collections and the ``gridsight-test`` MinIO bucket. This module:

1. recreates the test database and applies the Alembic migrations (which also seed the
   reference users, equipment and history the tests rely on);
2. ingests the reference manual (with the model doubles of tests/doubles.py);
3. at session end drops the database, the test collections and the test bucket, and
   permanently deletes the MLflow experiments the tests created (named ``_test_…``).

The developer's real data (tickets, approvals, revisions, vectors, figures) is never touched.
Set GRIDSIGHT_KEEP_TEST_DATA=1 to keep the test stores for debugging.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

if TYPE_CHECKING:
    from collections.abc import Iterator

    from gridsight.config import Settings

logger = logging.getLogger(__name__)

PDF = Path("data/knowledge_base/source_pdfs/iea_el_imaging_2018.pdf")
DOC_ID = "IEA-PVPS-EL-2018"
DEV_REVISION = "1.1"
MLFLOW_TEST_PREFIX = "_test_"
MLFLOW_CONTAINER = "gridsight-mlflow"

# Run inside the MLflow container: permanently delete (metadata + artifacts) the given
# experiments. Credentials come from the container's own environment, never the command line.
_MLFLOW_GC = """
import os, subprocess, sys
from sqlalchemy.engine import URL
url = URL.create('postgresql', username=os.environ['POSTGRES_USER'],
                 password=os.environ['POSTGRES_PASSWORD'], host=os.environ['POSTGRES_HOST'],
                 port=int(os.environ['POSTGRES_PORT']), database=os.environ['MLFLOW_DB'])
env = dict(os.environ, MLFLOW_TRACKING_URI='http://localhost:5000')
sys.exit(subprocess.run(['mlflow', 'gc', '--backend-store-uri',
                         url.render_as_string(hide_password=False),
                         '--experiment-ids', sys.argv[1]], env=env).returncode)
"""


def _admin_engine(settings: Settings):  # type: ignore[no-untyped-def]
    url = make_url(settings.postgres_dsn).set(database="postgres")
    return create_engine(url, isolation_level="AUTOCOMMIT")


def _drop_database(settings: Settings) -> None:
    from gridsight.storage import db

    db._engine_for.cache_clear()  # pools of the test DB are dropped with it
    engine = _admin_engine(settings)
    with engine.connect() as conn:
        conn.execute(text(f'DROP DATABASE IF EXISTS "{settings.postgres_db}" WITH (FORCE)'))
    engine.dispose()


def _create_database(settings: Settings) -> None:
    from alembic import command
    from alembic.config import Config

    _drop_database(settings)  # leftovers of an interrupted session
    engine = _admin_engine(settings)
    with engine.connect() as conn:
        conn.execute(text(f'CREATE DATABASE "{settings.postgres_db}"'))
    engine.dispose()
    command.upgrade(Config("alembic.ini"), "head")


def _drop_vector_and_object_stores(settings: Settings) -> None:
    from gridsight.storage.minio import MinIOStorageAdapter
    from gridsight.storage.qdrant import QdrantStorageAdapter

    qdrant = QdrantStorageAdapter(settings)
    for coll in (qdrant.TEXT_COLLECTION, qdrant.VISUAL_COLLECTION):
        if qdrant.client.collection_exists(coll):
            qdrant.client.delete_collection(coll)
    qdrant.client.close()

    minio = MinIOStorageAdapter(settings)
    bucket = minio.BUCKET_DOCUMENTS
    if minio.client.bucket_exists(bucket):
        minio.delete_objects_by_prefix("")
        minio.client.remove_bucket(bucket)


def _purge_mlflow_test_experiments(settings: Settings) -> None:
    """Hard-delete `_test_*` experiments (MLflow's own delete is a soft delete)."""
    try:
        from mlflow.entities import ViewType
        from mlflow.tracking import MlflowClient
    except ImportError:  # `experiment` extra not installed: no MLflow test ran
        return
    try:
        client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
        exps = [
            e
            for e in client.search_experiments(view_type=ViewType.ALL)
            if e.name.startswith(MLFLOW_TEST_PREFIX)
        ]
        for e in exps:
            if e.lifecycle_stage == "active":
                client.delete_experiment(e.experiment_id)
    except Exception:  # MLflow unreachable: its tests were skipped or failed on their own
        logger.warning("MLflow unreachable; test experiments not purged", exc_info=True)
        return
    if not exps:
        return
    docker = shutil.which("docker")
    if docker is None:
        logger.warning(
            "docker CLI not found; %d MLflow test experiments left soft-deleted", len(exps)
        )
        return
    ids = ",".join(e.experiment_id for e in exps)
    result = subprocess.run(
        [docker, "exec", MLFLOW_CONTAINER, "python", "-c", _MLFLOW_GC, ids],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if result.returncode != 0:
        logger.warning("mlflow gc failed: %s", result.stderr[-2000:])


@pytest.fixture(scope="session", autouse=True)
def isolated_stores(settings: Settings, model_doubles: None) -> Iterator[None]:
    if not settings.postgres_db.endswith("_test"):  # never recreate a real database
        pytest.exit(f"Refusing to run integration tests on database {settings.postgres_db!r}")
    try:
        _create_database(settings)
    except Exception as exc:
        pytest.skip(f"Docker services unavailable: {exc}")

    from gridsight.ingestion.pipeline import DocumentIngestionPipeline

    DocumentIngestionPipeline(settings=settings).ingest(
        PDF,
        document_id=DOC_ID,
        revision=DEV_REVISION,
        title="Manuel de Maintenance PV-SITE 01",
        equipment_family="PV-SITE-01",
    )

    yield

    if os.environ.get("GRIDSIGHT_KEEP_TEST_DATA") == "1":
        return
    _drop_vector_and_object_stores(settings)
    _drop_database(settings)
    _purge_mlflow_test_experiments(settings)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip the integration suite until the GridSight reference PDF has been placed.

    The suite was written against the former single-manual corpus; its content assertions
    must be retargeted to the GridSight knowledge base during the ingestion phase.
    """
    if PDF.exists():
        return
    marker = pytest.mark.skip(reason=f"GridSight knowledge-base PDF not placed yet: {PDF}")
    for item in items:
        if "tests/integration" in item.nodeid.replace("\\", "/"):
            item.add_marker(marker)
