"""
Document API Routes
===================
POST   /api/v1/documents/upload      Upload & start ingestion
GET    /api/v1/documents/            List documents
GET    /api/v1/documents/{id}        Get single document
DELETE /api/v1/documents/{id}        Delete document + chunks
POST   /api/v1/documents/{id}/reprocess  Re-run ingestion
POST   /api/v1/search                Semantic search
"""
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.database import get_db
from app.core.exceptions import (
    FileTooLargeError,
    UnsupportedFileTypeError,
    to_http_exception,
)
from app.core.logging import get_logger
from app.models.document import Document, DocumentChunk, DocumentStatus
from app.schemas.document import (
    DocumentListResponse,
    DocumentResponse,
    UploadInitResponse,
)
from app.services.embeddings.embedding_service import get_embedding_service
from app.services.ingestion.pipeline import IngestionPipeline
from app.services.storage.s3_service import get_storage_service

router = APIRouter()
logger = get_logger(__name__)


# ── Helpers ─────────────────────────────────────────────────────────────────

def _detect_file_type(filename: str) -> str:
    suffix = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return suffix


def _validate_upload(file: UploadFile, content: bytes) -> str:
    """Validate file type and size. Returns detected file type."""
    size_mb = len(content) / (1024 * 1024)
    if size_mb > settings.max_upload_size_mb:
        raise to_http_exception(
            FileTooLargeError(size_mb, settings.max_upload_size_mb)
        )

    file_type = _detect_file_type(file.filename or "")
    if file_type not in settings.allowed_extensions_list:
        raise to_http_exception(
            UnsupportedFileTypeError(file_type, settings.allowed_extensions_list)
        )
    return file_type


# ── Routes ───────────────────────────────────────────────────────────────────

@router.post(
    "/upload",
    response_model=UploadInitResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload a document and start ingestion",
)
async def upload_document(
    file: Annotated[UploadFile, File(description="Document file (PDF, DOCX, TXT, MD)")],
    db: AsyncSession = Depends(get_db),
):
    """
    1. Validate file (type + size)
    2. Upload raw bytes to S3/MinIO
    3. Create Document record (status=PENDING)
    4. Run ingestion pipeline synchronously (Day 2 moves this to Celery)
    5. Return 202 with document_id for polling
    """
    content = await file.read()
    file_type = _validate_upload(file, content)

    doc_id = uuid.uuid4()
    storage = get_storage_service()

    # Upload to object storage
    s3_key = await storage.upload_file(
        file_data=content,
        document_id=str(doc_id),
        filename=file.filename or f"{doc_id}.{file_type}",
        content_type=file.content_type or "application/octet-stream",
    )

    # Create DB record
    document = Document(
        id=doc_id,
        filename=f"{doc_id}.{file_type}",
        original_filename=file.filename or "unknown",
        file_size=len(content),
        mime_type=file.content_type or "application/octet-stream",
        file_type=file_type,
        s3_key=s3_key,
        status=DocumentStatus.PENDING,
        doc_metadata={},
    )
    db.add(document)
    await db.commit()
    await db.refresh(document)

    logger.info(
        "Document uploaded",
        document_id=str(doc_id),
        filename=file.filename,
        size_bytes=len(content),
        file_type=file_type,
    )

    # Run pipeline (sync in Day 1; async Celery task in Day 2)
    try:
        pipeline = IngestionPipeline(
            db=db,
            storage=storage,
            embedding_service=get_embedding_service(),
        )
        await pipeline.run(str(doc_id))
    except Exception as exc:
        logger.error("Pipeline failed after upload", document_id=str(doc_id), error=str(exc))
        # Status is already set to FAILED inside pipeline.run()

    return UploadInitResponse(
        document_id=doc_id,
        filename=file.filename or "unknown",
        status="processing",
        task_id=str(doc_id),
    )


@router.get("/", response_model=DocumentListResponse, summary="List all documents")
async def list_documents(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    status_filter: str | None = Query(None, alias="status"),
    db: AsyncSession = Depends(get_db),
):
    q = select(Document).order_by(Document.created_at.desc())
    if status_filter:
        q = q.where(Document.status == status_filter)

    # Total count
    count_result = await db.execute(select(func.count()).select_from(q.subquery()))
    total = count_result.scalar_one()

    # Paginated results
    q = q.offset((page - 1) * page_size).limit(page_size)
    result = await db.execute(q)
    documents = result.scalars().all()

    return DocumentListResponse(
        items=[DocumentResponse.model_validate(d) for d in documents],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/{document_id}", response_model=DocumentResponse, summary="Get document by ID")
async def get_document(document_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Document).where(Document.id == document_id))
    doc = result.scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document {document_id} not found")
    return DocumentResponse.model_validate(doc)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete document")
async def delete_document(document_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Document).where(Document.id == document_id))
    doc = result.scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document {document_id} not found")

    # Delete from object storage
    try:
        storage = get_storage_service()
        await storage.delete_file(doc.s3_key)
    except Exception as e:
        logger.warning("Storage delete failed (continuing)", error=str(e))

    # Cascade deletes chunks via DB relationship
    await db.delete(doc)
    await db.commit()
    logger.info("Document deleted", document_id=str(document_id))


@router.post("/{document_id}/reprocess", response_model=UploadInitResponse)
async def reprocess_document(document_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    """Re-run the ingestion pipeline on an already-uploaded document."""
    result = await db.execute(select(Document).where(Document.id == document_id))
    doc = result.scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document {document_id} not found")

    # Remove old chunks
    await db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == document_id))
    doc.status = DocumentStatus.PENDING
    doc.error_message = None
    doc.chunk_count = None
    await db.commit()

    pipeline = IngestionPipeline(
        db=db,
        storage=get_storage_service(),
        embedding_service=get_embedding_service(),
    )
    await pipeline.run(str(document_id))

    return UploadInitResponse(
        document_id=document_id,
        filename=doc.original_filename,
        status="processing",
        task_id=str(document_id),
    )


@router.post("/search", summary="Semantic search across indexed documents")
async def search_documents(
    query: str = Query(..., min_length=1, max_length=1000),
    top_k: int = Query(5, ge=1, le=20),
    document_ids: list[uuid.UUID] | None = Query(None),
    db: AsyncSession = Depends(get_db),
):
    """
    Embed the query and perform cosine similarity search against all
    indexed document chunks. Returns the top-k most relevant chunks
    with source document info.
    """
    embedder = get_embedding_service()
    query_embedding = await embedder.embed_query(query)

    # pgvector cosine distance search
    from pgvector.sqlalchemy import Vector
    from sqlalchemy import cast, text

    embedding_col = DocumentChunk.embedding
    distance = embedding_col.cosine_distance(query_embedding)

    q = (
        select(DocumentChunk, Document, distance.label("distance"))
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(Document.status == DocumentStatus.COMPLETED)
        .order_by(distance)
        .limit(top_k)
    )

    if document_ids:
        q = q.where(DocumentChunk.document_id.in_(document_ids))

    result = await db.execute(q)
    rows = result.all()

    return {
        "query": query,
        "results": [
            {
                "chunk_id": str(row.DocumentChunk.id),
                "document_id": str(row.DocumentChunk.document_id),
                "document_name": row.Document.original_filename,
                "content": row.DocumentChunk.content,
                "similarity": round(1 - row.distance, 4),
                "chunk_index": row.DocumentChunk.chunk_index,
                "chunk_metadata": row.DocumentChunk.chunk_metadata,
            }
            for row in rows
        ],
        "total": len(rows),
    }
