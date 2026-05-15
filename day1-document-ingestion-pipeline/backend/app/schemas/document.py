from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field, computed_field


# ─── Document Schemas ────────────────────────────────────

class DocumentBase(BaseModel):
    filename: str
    content_type: str
    file_type: str
    file_size: int


class DocumentCreate(DocumentBase):
    s3_key: str
    task_id: str | None = None
    doc_metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentResponse(DocumentBase):
    id: UUID
    status: str
    char_count: int | None
    chunk_count: int | None
    error_message: str | None
    task_id: str | None
    doc_metadata: dict[str, Any]
    created_at: datetime
    updated_at: datetime

    @computed_field
    @property
    def size_human(self) -> str:
        """Human-readable file size."""
        size = self.file_size
        for unit in ("B", "KB", "MB", "GB"):
            if size < 1024:
                return f"{size:.1f} {unit}"
            size /= 1024
        return f"{size:.1f} TB"

    model_config = {"from_attributes": True}


class DocumentListResponse(BaseModel):
    items: list[DocumentResponse]
    total: int
    page: int
    page_size: int


# ─── Upload Schemas ──────────────────────────────────────

class UploadInitResponse(BaseModel):
    """Returned immediately after file upload, before processing completes."""
    document_id: UUID
    filename: str
    status: str
    task_id: str
    message: str = "Document uploaded successfully. Processing started."


# ─── Chunk Schemas ───────────────────────────────────────

class ChunkResponse(BaseModel):
    id: UUID
    document_id: UUID
    chunk_index: int
    content: str
    char_count: int
    token_count: int
    chunk_metadata: dict[str, Any]

    model_config = {"from_attributes": True}


# ─── Processing Status Schema ────────────────────────────

class ProcessingStatusResponse(BaseModel):
    document_id: UUID
    status: str
    task_id: str | None
    progress: dict[str, Any] = Field(default_factory=dict)
    error_message: str | None = None


# ─── Health Schemas ──────────────────────────────────────

class ServiceHealth(BaseModel):
    status: str  # "ok" | "degraded" | "down"
    latency_ms: float | None = None
    detail: str | None = None


class HealthResponse(BaseModel):
    status: str
    version: str
    services: dict[str, ServiceHealth]
