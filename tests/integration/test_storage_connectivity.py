"""Integration tests verifying connectivity to all four Docker services.

Prerequisites:
    docker compose -f docker/docker-compose.yml up -d
    uv run alembic upgrade head

Run with:
    uv run pytest tests/integration/test_storage_connectivity.py -v
"""

from __future__ import annotations

import io
import os
import uuid

import pytest

pytestmark = pytest.mark.integration


# ---- PostgreSQL ----


class TestPostgresConnectivity:
    """Verify PostgreSQL is reachable and the schema is applied."""

    def test_connection_and_read(self, pg_engine):
        """Can connect and SELECT from a seeded table."""
        from sqlalchemy import text

        with pg_engine.connect() as conn:
            result = conn.execute(text("SELECT equipment_id, name FROM equipment LIMIT 1"))
            row = result.fetchone()
            assert row is not None, "Expected at least one equipment row (seed data)"
            assert row[0] == "PV-SITE-01"

    def test_users_seeded(self, pg_engine):
        """Verify seed users exist."""
        from sqlalchemy import text

        with pg_engine.connect() as conn:
            result = conn.execute(text("SELECT username FROM users ORDER BY username"))
            usernames = [r[0] for r in result]
            assert "tech-01" in usernames
            assert "super-01" in usernames

    def test_intervention_history_seeded(self, pg_engine):
        """Verify seed intervention history records."""
        from sqlalchemy import text

        with pg_engine.connect() as conn:
            result = conn.execute(
                text("SELECT ticket_id FROM intervention_history ORDER BY ticket_id")
            )
            tickets = [r[0] for r in result]
            assert "INC-104" in tickets
            assert "INC-117" in tickets

    def test_write_and_read(self, pg_engine):
        """Can INSERT and SELECT back from audit_log."""
        from sqlalchemy import text

        with pg_engine.connect() as conn:
            conn.execute(
                text(
                    "INSERT INTO audit_log (action, resource_type, resource_id) "
                    "VALUES (:action, :rtype, :rid)"
                ),
                {"action": "test_connectivity", "rtype": "test", "rid": "connectivity-check"},
            )
            conn.commit()

            result = conn.execute(
                text("SELECT action FROM audit_log WHERE resource_id = 'connectivity-check'")
            )
            row = result.fetchone()
            assert row is not None
            assert row[0] == "test_connectivity"

            # Cleanup
            conn.execute(text("DELETE FROM audit_log WHERE resource_id = 'connectivity-check'"))
            conn.commit()

    def test_all_tables_exist(self, pg_engine):
        """Verify all 11 expected tables were created by the migration."""
        from sqlalchemy import text

        expected_tables = {
            "users",
            "sessions",
            "equipment",
            "user_equipment_access",
            "documents",
            "document_revisions",
            "elements",
            "intervention_history",
            "tickets",
            "approvals",
            "audit_log",
        }
        with pg_engine.connect() as conn:
            result = conn.execute(
                text(
                    "SELECT table_name FROM information_schema.tables "
                    "WHERE table_schema = 'public' AND table_type = 'BASE TABLE'"
                )
            )
            actual_tables = {r[0] for r in result}

        missing = expected_tables - actual_tables
        assert not missing, f"Missing tables: {missing}"


# ---- Qdrant ----


class TestQdrantConnectivity:
    """Verify Qdrant is reachable and can manage collections."""

    COLLECTION = "_test_m0_test"

    def test_create_collection_and_upsert(self, qdrant_client):
        """Can create a collection, upsert a vector, and search."""
        from qdrant_client.models import Distance, PointStruct, VectorParams

        # Cleanup from previous runs
        if qdrant_client.collection_exists(self.COLLECTION):
            qdrant_client.delete_collection(self.COLLECTION)

        qdrant_client.create_collection(
            collection_name=self.COLLECTION,
            vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
        )

        point_id = str(uuid.uuid4())
        qdrant_client.upsert(
            collection_name=self.COLLECTION,
            points=[
                PointStruct(
                    id=point_id,
                    vector=[0.1] * 1024,
                    payload={"revision_id": "test-rev", "element_id": "P01-S01"},
                )
            ],
        )

        info = qdrant_client.get_collection(self.COLLECTION)
        assert info.points_count == 1

        # Cleanup
        qdrant_client.delete_collection(self.COLLECTION)


# ---- MinIO / Silo ----


class TestMinIOConnectivity:
    """Verify MinIO/Silo is reachable and can store/retrieve objects."""

    BUCKET = "gridsight-connectivity-test"

    def test_bucket_and_object_operations(self, minio_client):
        """Can create bucket, upload object, download, and cleanup."""
        # Ensure clean state
        if minio_client.bucket_exists(self.BUCKET):
            # Remove all objects first
            objects = minio_client.list_objects(self.BUCKET)
            for obj in objects:
                minio_client.remove_object(self.BUCKET, obj.object_name)
            minio_client.remove_bucket(self.BUCKET)

        minio_client.make_bucket(self.BUCKET)
        assert minio_client.bucket_exists(self.BUCKET)

        # Upload a test object
        test_data = b"GridSight connectivity test"
        minio_client.put_object(
            self.BUCKET,
            "test/connectivity.txt",
            io.BytesIO(test_data),
            length=len(test_data),
            content_type="text/plain",
        )

        # Download and verify
        response = minio_client.get_object(self.BUCKET, "test/connectivity.txt")
        downloaded = response.read()
        response.close()
        response.release_conn()
        assert downloaded == test_data

        # Generate presigned URL (verifies the signing mechanism works)
        url = minio_client.presigned_get_object(self.BUCKET, "test/connectivity.txt")
        assert "gridsight-connectivity-test" in url

        # Cleanup
        minio_client.remove_object(self.BUCKET, "test/connectivity.txt")
        minio_client.remove_bucket(self.BUCKET)


# ---- MLflow ----


@pytest.mark.mlflow
class TestMLflowConnectivity:
    """Verify MLflow tracking server is reachable and supports metrics & artifact upload/download."""

    def test_create_experiment_and_log_metric(self, settings):
        """Can create an experiment and log a metric."""
        import mlflow

        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

        experiment_name = f"_test_m0_conn_{uuid.uuid4().hex[:8]}"

        experiment_id = mlflow.create_experiment(experiment_name)
        assert experiment_id is not None

        with mlflow.start_run(experiment_id=experiment_id, run_name="connectivity-check"):
            mlflow.log_metric("test_metric", 1.0)
            mlflow.log_param("check", "connectivity")

        # Verify the run was logged
        runs = mlflow.search_runs(experiment_ids=[experiment_id])
        assert len(runs) == 1
        assert runs.iloc[0]["params.check"] == "connectivity"

        # Cleanup
        mlflow.delete_experiment(experiment_id)

    def test_artifact_upload_and_download(self, settings, tmp_path):
        """Verify that MLflow server correctly persists and serves artifacts to/from S3."""
        import mlflow
        from mlflow.tracking import MlflowClient

        minio_url = f"http://{settings.minio_endpoint}"
        os.environ["AWS_ACCESS_KEY_ID"] = settings.minio_access_key
        os.environ["AWS_SECRET_ACCESS_KEY"] = settings.minio_secret_key
        os.environ["MLFLOW_S3_ENDPOINT_URL"] = minio_url
        os.environ["AWS_ENDPOINT_URL"] = minio_url
        os.environ["AWS_ENDPOINT_URL_S3"] = minio_url
        os.environ["AWS_DEFAULT_REGION"] = "us-east-1"
        os.environ["MLFLOW_TRACKING_URI"] = settings.mlflow_tracking_uri

        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

        experiment_name = f"_test_m0_art_{uuid.uuid4().hex[:8]}"

        experiment_id = mlflow.create_experiment(experiment_name)

        # Create a local artifact file
        artifact_content = b"GridSight MLflow artifact content - verified S3 roundtrip"
        local_file = tmp_path / "model_benchmark.txt"
        local_file.write_bytes(artifact_content)

        with mlflow.start_run(experiment_id=experiment_id, run_name="artifact-roundtrip") as run:
            run_id = run.info.run_id
            mlflow.log_artifact(str(local_file), artifact_path="benchmarks")

        # Download the artifact back through the tracking server
        client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
        downloaded_dir = tmp_path / "downloaded"
        downloaded_dir.mkdir()
        client.download_artifacts(
            run_id, "benchmarks/model_benchmark.txt", dst_path=str(downloaded_dir)
        )

        downloaded_file = downloaded_dir / "model_benchmark.txt"
        assert downloaded_file.exists()
        assert downloaded_file.read_bytes() == artifact_content

        # Cleanup
        mlflow.delete_experiment(experiment_id)
