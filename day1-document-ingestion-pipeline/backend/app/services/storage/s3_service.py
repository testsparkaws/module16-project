import io
from pathlib import Path
from uuid import uuid4

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from app.core.config import get_settings
from app.core.exceptions import StorageError
from app.core.logging import get_logger

settings = get_settings()
logger = get_logger(__name__)


class StorageService:
    """
    Abstraction over S3/MinIO for document file storage.
    Handles upload, download, presigned URLs, and deletion.
    """

    def __init__(self):
        kwargs = {
            "aws_access_key_id": settings.aws_access_key_id,
            "aws_secret_access_key": settings.aws_secret_access_key,
            "region_name": settings.aws_region,
        }
        # Use endpoint_url for MinIO in local dev
        if settings.s3_endpoint_url:
            kwargs["endpoint_url"] = settings.s3_endpoint_url

        self._client = boto3.client("s3", **kwargs)
        self._bucket = settings.s3_bucket_name
        self._prefix = settings.s3_prefix

    def _make_key(self, document_id: str, filename: str) -> str:
        """Build a deterministic S3 key for a document."""
        extension = Path(filename).suffix.lower()
        return f"{self._prefix}{document_id}{extension}"

    async def upload_file(
        self,
        file_data: bytes,
        document_id: str,
        filename: str,
        content_type: str,
    ) -> str:
        """
        Upload file bytes to S3. Returns the S3 key.
        Thread-safe: boto3 client is used in a thread pool in production.
        """
        s3_key = self._make_key(document_id, filename)
        try:
            self._client.put_object(
                Bucket=self._bucket,
                Key=s3_key,
                Body=file_data,
                ContentType=content_type,
                Metadata={
                    "original-filename": filename,
                    "document-id": document_id,
                },
            )
            logger.info(
                "File uploaded to S3",
                key=s3_key,
                size_bytes=len(file_data),
                document_id=document_id,
            )
            return s3_key
        except (BotoCoreError, ClientError) as e:
            logger.error("S3 upload failed", key=s3_key, error=str(e))
            raise StorageError(f"Upload failed: {e}") from e

    async def download_file(self, s3_key: str) -> bytes:
        """Download a file from S3 and return raw bytes."""
        try:
            response = self._client.get_object(Bucket=self._bucket, Key=s3_key)
            return response["Body"].read()
        except (BotoCoreError, ClientError) as e:
            logger.error("S3 download failed", key=s3_key, error=str(e))
            raise StorageError(f"Download failed: {e}") from e

    async def get_presigned_url(self, s3_key: str, expires_in: int = 3600) -> str:
        """Generate a presigned URL for direct browser download."""
        try:
            return self._client.generate_presigned_url(
                "get_object",
                Params={"Bucket": self._bucket, "Key": s3_key},
                ExpiresIn=expires_in,
            )
        except (BotoCoreError, ClientError) as e:
            raise StorageError(f"Presigned URL generation failed: {e}") from e

    async def delete_file(self, s3_key: str) -> None:
        """Delete a file from S3."""
        try:
            self._client.delete_object(Bucket=self._bucket, Key=s3_key)
            logger.info("File deleted from S3", key=s3_key)
        except (BotoCoreError, ClientError) as e:
            logger.warning("S3 delete failed", key=s3_key, error=str(e))
            raise StorageError(f"Delete failed: {e}") from e

    async def file_exists(self, s3_key: str) -> bool:
        """Check if a file exists in S3 without downloading it."""
        try:
            self._client.head_object(Bucket=self._bucket, Key=s3_key)
            return True
        except ClientError as e:
            if e.response["Error"]["Code"] == "404":
                return False
            raise StorageError(f"Head object failed: {e}") from e


# Singleton instance
_storage_service: StorageService | None = None


def get_storage_service() -> StorageService:
    global _storage_service
    if _storage_service is None:
        _storage_service = StorageService()
    return _storage_service
