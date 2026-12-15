"""MLflow pre-flight initialization and server startup script.

Ensures:
1. PostgreSQL dedicated tracking database 'mlflow_db' exists, owned by its own login role
   (MLFLOW_DB_USER): the tracking server never connects as the PostgreSQL owner, and that
   role cannot connect to the GridSight database.
2. S3 bucket 'mlflow-artifacts' exists in MinIO/Silo with idempotent error handling.
3. Launches 'mlflow server' using os.execvp (replaces PID 1 for signal handling).
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any

import boto3
import botocore.exceptions
import psycopg2
from psycopg2 import sql
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT
from sqlalchemy.engine import URL, make_url


def build_database_url(
    *,
    user: str,
    password: str,
    host: str,
    port: int,
    database: str,
    drivername: str = "postgresql+psycopg2",
) -> URL:
    """Build a SQLAlchemy URL safely handling special characters in credentials."""
    return URL.create(
        drivername=drivername,
        username=user,
        password=password,
        host=host,
        port=int(port),
        database=database,
    )


def build_mlflow_cmd(
    backend_uri: str,
    artifacts_dest: str,
    host: str = "0.0.0.0",  # noqa: S104 - inside the container; published on 127.0.0.1
    port: str = "5000",
    workers: str = "1",
) -> list[str]:
    """Construct the MLflow server CLI command arguments."""
    return [
        "mlflow",
        "server",
        "--host",
        host,
        "--port",
        port,
        "--workers",
        workers,
        "--backend-store-uri",
        backend_uri,
        "--artifacts-destination",
        artifacts_dest,
        "--serve-artifacts",
    ]


def sanitize_cmd(cmd: list[str]) -> list[str]:
    """Return a sanitized copy of the CLI command, masking passwords in connection URIs."""
    sanitized: list[str] = []
    i = 0
    while i < len(cmd):
        arg = cmd[i]
        if arg == "--backend-store-uri" and i + 1 < len(cmd):
            uri_str = cmd[i + 1]
            try:
                parsed = make_url(uri_str)
                masked_uri = parsed.render_as_string(hide_password=True)
                sanitized.extend([arg, masked_uri])
            except Exception:  # noqa: BLE001 - unparsable: hide the whole URI
                sanitized.extend([arg, "***"])
            i += 2
        else:
            sanitized.append(arg)
            i += 1
    return sanitized


def tracking_user() -> str:
    """Login role of the tracking server (owner of its database only)."""
    return os.environ.get("MLFLOW_DB_USER", "mlflow")


def ensure_tracking_role(cur: Any, *, owner: str, database: str) -> None:
    """Create or update MLFLOW_DB_USER: LOGIN, no other privilege, no access to `database`."""
    name = tracking_user()
    password = os.environ["MLFLOW_DB_PASSWORD"]
    if name == owner:
        raise SystemExit("[MLflow Init] FATAL: MLFLOW_DB_USER must differ from POSTGRES_USER")
    cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (name,))
    verb = "ALTER" if cur.fetchone() else "CREATE"
    cur.execute(
        sql.SQL(
            verb + " ROLE {} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT PASSWORD {}"
        ).format(sql.Identifier(name), sql.Literal(password))
    )
    # PUBLIC may connect to the GridSight database: the tracking role must not.
    cur.execute(
        sql.SQL("REVOKE CONNECT ON DATABASE {} FROM PUBLIC").format(sql.Identifier(database))
    )


def hand_over_tables(host: str, port: int, user: str, password: str, target_db: str) -> None:
    """Give MLFLOW_DB_USER the tables a previous version created as the PostgreSQL owner."""
    conn = psycopg2.connect(
        host=host, port=port, user=user, password=password, dbname=target_db, connect_timeout=5
    )
    conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
    with conn.cursor() as cur:
        cur.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public' AND tableowner = %s",
            (user,),
        )
        for (table,) in cur.fetchall():
            cur.execute(
                sql.SQL("ALTER TABLE public.{} OWNER TO {}").format(
                    sql.Identifier(table), sql.Identifier(tracking_user())
                )
            )
    conn.close()


def ensure_postgres_db() -> None:
    """Ensure the dedicated MLflow tracking database exists in PostgreSQL."""
    host = os.environ.get("POSTGRES_HOST", "postgres")
    port = int(os.environ.get("POSTGRES_PORT", "5432"))
    user = os.environ.get("POSTGRES_USER", "gridsight")
    password = os.environ["POSTGRES_PASSWORD"]
    default_db = os.environ.get("POSTGRES_DB", "gridsight")
    target_db = os.environ.get("MLFLOW_DB", "mlflow_db")

    print(
        f"[MLflow Init] Checking PostgreSQL tracking database '{target_db}' on {host}:{port}...",
        flush=True,
    )

    # Retry loop in case postgres is still finishing initialization
    max_retries = 15
    for attempt in range(1, max_retries + 1):
        try:
            conn = psycopg2.connect(
                host=host,
                port=port,
                user=user,
                password=password,
                dbname=default_db,
                connect_timeout=5,
            )
            conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
            with conn.cursor() as cur:
                ensure_tracking_role(cur, owner=user, database=default_db)
                cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (target_db,))
                exists = cur.fetchone() is not None
                db = sql.Identifier(target_db)
                role = sql.Identifier(tracking_user())
                if not exists:
                    print(f"[MLflow Init] Creating dedicated database '{target_db}'...", flush=True)
                    cur.execute(sql.SQL("CREATE DATABASE {} OWNER {}").format(db, role))
                else:
                    print(f"[MLflow Init] Database '{target_db}' already exists.", flush=True)
                    cur.execute(sql.SQL("ALTER DATABASE {} OWNER TO {}").format(db, role))
                cur.execute(sql.SQL("REVOKE ALL ON DATABASE {} FROM PUBLIC").format(db))
            conn.close()
            if exists:
                hand_over_tables(host, port, user, password, target_db)
            return
        except psycopg2.OperationalError as e:
            err_msg = str(e)
            if password and password in err_msg:
                err_msg = err_msg.replace(password, "***")
            if attempt == max_retries:
                print(
                    f"[MLflow Init] FATAL: Could not connect to PostgreSQL after {max_retries} attempts: {err_msg}",
                    flush=True,
                )
                sys.exit(1)
            print(
                f"[MLflow Init] PostgreSQL not ready (attempt {attempt}/{max_retries}). Retrying in 2s...",
                flush=True,
            )
            time.sleep(2)


def ensure_s3_bucket() -> None:
    """Ensure the MLflow artifacts bucket exists in S3 (MinIO/Silo)."""
    endpoint = os.environ.get("MINIO_ENDPOINT", "http://minio:9000")
    access_key = os.environ.get("AWS_ACCESS_KEY_ID", "gridsight")
    secret_key = os.environ["AWS_SECRET_ACCESS_KEY"]
    bucket = os.environ.get("MLFLOW_ARTIFACTS_BUCKET", "mlflow-artifacts")

    print(f"[MLflow Init] Checking S3 artifacts bucket '{bucket}' on {endpoint}...", flush=True)

    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
    )

    try:
        s3.head_bucket(Bucket=bucket)
        print(f"[MLflow Init] S3 bucket '{bucket}' already exists.", flush=True)
    except botocore.exceptions.ClientError as e:
        status_code = e.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        error_code = e.response.get("Error", {}).get("Code")
        # 404 or NoSuchBucket indicates the bucket legitimately does not exist yet
        if status_code == 404 or error_code in ("404", "NoSuchBucket"):
            print(f"[MLflow Init] Creating S3 bucket '{bucket}'...", flush=True)
            s3.create_bucket(Bucket=bucket)
            print(f"[MLflow Init] S3 bucket '{bucket}' created successfully.", flush=True)
        else:
            err_msg = str(e)
            if secret_key and secret_key in err_msg:
                err_msg = err_msg.replace(secret_key, "***")
            print(
                f"[MLflow Init] FATAL: S3 check failed with unexpected error ({error_code}, HTTP {status_code}): {err_msg}",
                flush=True,
            )
            raise


def start_mlflow_server() -> None:
    """Launch the MLflow tracking server via os.execvp."""
    host = os.environ.get("POSTGRES_HOST", "postgres")
    port = int(os.environ.get("POSTGRES_PORT", "5432"))
    user = tracking_user()
    password = os.environ["MLFLOW_DB_PASSWORD"]
    target_db = os.environ.get("MLFLOW_DB", "mlflow_db")
    bucket = os.environ.get("MLFLOW_ARTIFACTS_BUCKET", "mlflow-artifacts")

    database_url = build_database_url(
        drivername="postgresql+psycopg2",
        user=user,
        password=password,
        host=host,
        port=port,
        database=target_db,
    )

    backend_uri = database_url.render_as_string(hide_password=False)
    artifacts_dest = f"s3://{bucket}/"

    cmd = build_mlflow_cmd(backend_uri=backend_uri, artifacts_dest=artifacts_dest)
    sanitized_cmd = sanitize_cmd(cmd)

    print("[MLflow Init] Starting MLflow server...", flush=True)
    print(f"[MLflow Init] Executing: {' '.join(sanitized_cmd)}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os.execvp("mlflow", cmd)  # noqa: S606, S607 - fixed program, argument list (no shell)


if __name__ == "__main__":
    ensure_postgres_db()
    ensure_s3_bucket()
    start_mlflow_server()
