"""MinIO object storage adapter for PDFs, figure assets, and inspection uploads."""

from __future__ import annotations

import io
from datetime import timedelta
from pathlib import Path

import urllib3
from minio import Minio
from minio.deleteobjects import DeleteObject
from minio.error import S3Error

from gridsight.config import Settings, get_settings


def _http_client() -> urllib3.PoolManager:
    """Bounded waits and retries with backoff for transient errors (MinIO's default waits 5 min)."""
    return urllib3.PoolManager(
        timeout=urllib3.Timeout(connect=5, read=60),
        retries=urllib3.Retry(total=3, backoff_factor=0.5, status_forcelist=[500, 502, 503, 504]),
        maxsize=10,
    )


class MinIOStorageAdapter:
    """Manages document binaries, extracted figures, and presigned URLs in MinIO/S3."""

    BUCKET_DOCUMENTS = "gridsight-documents"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.BUCKET_DOCUMENTS = self.settings.minio_bucket
        self.client = Minio(
            endpoint=self.settings.minio_endpoint,
            access_key=self.settings.minio_access_key,
            secret_key=self.settings.minio_secret_key,
            secure=self.settings.minio_secure,
            http_client=_http_client(),
        )
        self._ensured_buckets: set[str] = set()

    def ensure_bucket(self, bucket_name: str | None = None) -> None:
        """Ensure the specified bucket exists."""
        bucket = bucket_name or self.BUCKET_DOCUMENTS
        if bucket in self._ensured_buckets:
            return
        if not self.client.bucket_exists(bucket):
            self.client.make_bucket(bucket)
        self._ensured_buckets.add(bucket)

    def upload_file(
        self,
        file_path: str | Path,
        object_name: str,
        bucket_name: str | None = None,
        content_type: str = "application/pdf",
    ) -> str:
        """Upload a local file to MinIO and return its object key."""
        bucket = bucket_name or self.BUCKET_DOCUMENTS
        self.ensure_bucket(bucket)

        path = Path(file_path)
        self.client.fput_object(
            bucket_name=bucket,
            object_name=object_name,
            file_path=str(path),
            content_type=content_type,
        )
        return object_name

    def upload_bytes(
        self,
        data: bytes,
        object_name: str,
        bucket_name: str | None = None,
        content_type: str = "image/png",
    ) -> str:
        """Upload raw bytes to MinIO and return its object key."""
        bucket = bucket_name or self.BUCKET_DOCUMENTS
        self.ensure_bucket(bucket)

        stream = io.BytesIO(data)
        self.client.put_object(
            bucket_name=bucket,
            object_name=object_name,
            data=stream,
            length=len(data),
            content_type=content_type,
        )
        return object_name

    def object_exists(self, object_name: str, bucket_name: str | None = None) -> bool:
        """Check if an object exists in MinIO.

        Only "not found" answers mean False. Any other failure (MinIO down, bad credentials)
        raises: reporting it as a missing object would hide the real cause.
        """
        bucket = bucket_name or self.BUCKET_DOCUMENTS
        try:
            self.client.stat_object(bucket_name=bucket, object_name=object_name)
            return True
        except S3Error as exc:
            if exc.code in {"NoSuchKey", "NoSuchBucket", "NoSuchObject"}:
                return False
            raise

    def get_presigned_url(
        self,
        object_name: str,
        bucket_name: str | None = None,
        expires_seconds: int = 3600,
    ) -> str:
        """Generate a time-limited presigned GET URL for secure asset retrieval."""
        bucket = bucket_name or self.BUCKET_DOCUMENTS
        return self.client.presigned_get_object(
            bucket_name=bucket,
            object_name=object_name,
            expires=timedelta(seconds=expires_seconds),
        )

    def download_bytes(self, object_name: str, bucket_name: str | None = None) -> bytes:
        """Download object content as raw bytes."""
        bucket = bucket_name or self.BUCKET_DOCUMENTS
        response = self.client.get_object(bucket_name=bucket, object_name=object_name)
        try:
            return response.read()
        finally:
            response.close()
            response.release_conn()

    def delete_objects_by_prefix(self, prefix: str, bucket_name: str | None = None) -> int:
        """Delete all objects under a prefix in one batched request (failed-revision cleanup)."""
        bucket = bucket_name or self.BUCKET_DOCUMENTS
        to_delete = [
            DeleteObject(obj.object_name)
            for obj in self.client.list_objects(bucket_name=bucket, prefix=prefix, recursive=True)
            if obj.object_name
        ]
        if not to_delete:
            return 0
        errors = list(self.client.remove_objects(bucket_name=bucket, delete_object_list=to_delete))
        if errors:
            raise RuntimeError(f"MinIO deletion failed for {len(errors)} object(s) under {prefix}")
        return len(to_delete)
