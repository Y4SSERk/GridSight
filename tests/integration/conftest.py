"""Integration-test isolation: every session runs on throwaway stores that are removed afterwards.

tests/conftest.py points the settings at a dedicated PostgreSQL database (``gridsight_test``),
``test_``-prefixed Qdrant collections and the ``gridsight-test`` MinIO bucket. This module:

1. recreates the test database, applies the Alembic migrations (which seed the reference
   users) and seeds the reference equipment, its access rights and intervention history;
2. generates the reference manual (tests/integration/reference_manual.py) and ingests it with
   the model doubles of tests/doubles.py;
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
from typing import TYPE_CHECKING

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from tests.integration.reference_manual import (
    DOC_ID,
    EQUIPMENT_ID,
    REVISION,
    TITLE,
    build_reference_manual,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from gridsight.config import Settings

logger = logging.getLogger(__name__)

TECH_ID = "a0000000-0000-0000-0000-000000000001"
SUPERVISOR_ID = "a0000000-0000-0000-0000-000000000002"
HISTORY = (
    (
        "INC-104",
        "2026-03-04",
        "Insulation fault AL-01 on string 3; connector replaced.",
        "resolved",
    ),
    ("INC-117", "2026-05-19", "String fuse B03 blown after an insulation fault.", "resolved"),
    (
        "INC-125",
        "2026-08-02",
        "Hotspot found by thermal imaging on module 12 of string 5.",
        "resolved",
    ),
    ("INC-130", "2026-10-21", "Cooling fan alarm AL-03 on the inverter controller.", "in_progress"),
)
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


def _seed_reference_data(settings: Settings) -> None:
    """The plant the reference manual describes: equipment, access rights, past interventions."""
    engine = create_engine(settings.postgres_dsn)
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO equipment (equipment_id, name, model, site) "
                "VALUES (:e, 'PV-SITE 01 plant', 'String inverter plant', 'PV-SITE 01')"
            ),
            {"e": EQUIPMENT_ID},
        )
        conn.execute(
            text(
                "INSERT INTO user_equipment_access (user_id, equipment_id, role, permissions) "
                "VALUES (:u, :e, :r, ARRAY['read', 'ticket_create'])"
            ),
            [
                {"u": TECH_ID, "e": EQUIPMENT_ID, "r": "technician"},
                {"u": SUPERVISOR_ID, "e": EQUIPMENT_ID, "r": "supervisor"},
            ],
        )
        conn.execute(
            text(
                "INSERT INTO intervention_history "
                "(ticket_id, equipment_id, event_date, observation, status) "
                "VALUES (:t, :e, CAST(:d AS date), :o, :s)"
            ),
            [{"t": t, "e": EQUIPMENT_ID, "d": d, "o": o, "s": st} for t, d, o, st in HISTORY],
        )
    engine.dispose()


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


@pytest.fixture(scope="session")
def reference_pdf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The generated reference manual (ingested once per session as PV-DOC-001 rev 1.1)."""
    return build_reference_manual(tmp_path_factory.mktemp("corpus") / "pv_doc_001.pdf")


@pytest.fixture(scope="session", autouse=True)
def isolated_stores(settings: Settings, model_doubles: None, reference_pdf: Path) -> Iterator[None]:
    if not settings.postgres_db.endswith("_test"):  # never recreate a real database
        pytest.exit(f"Refusing to run integration tests on database {settings.postgres_db!r}")
    try:
        _create_database(settings)
    except Exception as exc:
        pytest.skip(f"Docker services unavailable: {exc}")
    _seed_reference_data(settings)

    from gridsight.ingestion.pipeline import DocumentIngestionPipeline

    DocumentIngestionPipeline(settings=settings).ingest(
        reference_pdf,
        document_id=DOC_ID,
        revision=REVISION,
        title=TITLE,
        equipment_family=EQUIPMENT_ID,
    )

    yield

    if os.environ.get("GRIDSIGHT_KEEP_TEST_DATA") == "1":
        return
    _drop_vector_and_object_stores(settings)
    _drop_database(settings)
    _purge_mlflow_test_experiments(settings)
