"""
Ingestion Pipeline
==================
This is the heart of Day 1. It orchestrates the full pipeline:

  Upload (S3) → Parse → Chunk → Embed → Index (pgvector)

Called by the Celery worker so it runs asynchronously after the HTTP
upload endpoint returns a 202 Accepted to the client.
"""

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import DocumentProcessingError, UnsupportedFileTypeError
from app.core.logging import get_logger
from app.models.document import Document, DocumentChunk, DocumentStatus
from app.services.embeddings.embedding_service import EmbeddingService
from app.services.ingestion.chunker import DocumentChunker
from app.services.ingestion.parser import DocumentParser
from app.services.storage.s3_service import StorageService

logger = get_logger(__name__)


@dataclass
class IngestionResult:
    document_id: str
    status: str
    chunk_count: int
    char_count: int
    duration_seconds: float


class IngestionPipeline:
    """
    Orchestrates the full document ingestion pipeline.
    Designed to be called from a Celery task worker.
    """

    def __init__(
        self,
        db: AsyncSession,
        storage: StorageService,
        embedding_service: EmbeddingService,
        parser: DocumentParser | None = None,
        chunker: DocumentChunker | None = None,
    ):
        self.db = db
        self.storage = storage
        self.embedder = embedding_service
        self.parser = parser or DocumentParser()
        self.chunker = chunker or DocumentChunker()

    async def run(self, document_id: str) -> IngestionResult:
        """
        Execute the full pipeline for a single document.
        Updates document status in DB throughout processing.
        """
        start = datetime.now(UTC)
        logger.info("Starting ingestion pipeline", document_id=document_id)

        # 1. Fetch the document record
        doc = await self._get_document(document_id)
        if not doc:
            raise DocumentProcessingError(document_id, "Document record not found")

        try:
            # 2. Mark as processing
            await self._update_status(document_id, DocumentStatus.PROCESSING)

            # 3. Download file from S3
            logger.info("Downloading file", s3_key=doc.s3_key)
            file_bytes = await self.storage.download_file(doc.s3_key)

            # 4. Parse document → extract text
            logger.info("Parsing document", file_type=doc.file_type)
            parsed = self.parser.parse(file_bytes, doc.file_type, doc.filename)

            # 5. Chunk text into segments
            logger.info("Chunking document", char_count=len(parsed.text))
            chunks = self.chunker.chunk(parsed, document_id)

            if not chunks:
                raise DocumentProcessingError(document_id, "No text could be extracted")

            # 6. Embed all chunks (batched async calls to OpenAI)
            logger.info("Generating embeddings", chunk_count=len(chunks))
            embeddings = await self.embedder.embed_chunks(chunks)

            # 7. Persist chunks + embeddings to database
            logger.info("Persisting chunks to database")
            await self._save_chunks(document_id, chunks, embeddings)

            # 8. Update document metadata and mark complete
            total_chars = sum(c.char_count for c in chunks)
            await self._update_completion(
                document_id,
                chunk_count=len(chunks),
                char_count=total_chars,
                doc_metadata={**doc.doc_metadata, **parsed.metadata},
            )

            duration = (datetime.now(UTC) - start).total_seconds()
            logger.info(
                "Ingestion pipeline complete",
                document_id=document_id,
                chunks=len(chunks),
                duration_seconds=round(duration, 2),
            )

            return IngestionResult(
                document_id=document_id,
                status="completed",
                chunk_count=len(chunks),
                char_count=total_chars,
                duration_seconds=duration,
            )

        except Exception as e:
            logger.error(
                "Ingestion pipeline failed",
                document_id=document_id,
                error=str(e),
                exc_info=True,
            )
            await self._update_failure(document_id, str(e))
            raise DocumentProcessingError(document_id, str(e)) from e

    async def _get_document(self, document_id: str) -> Document | None:
        result = await self.db.execute(
            select(Document).where(Document.id == uuid.UUID(document_id))
        )
        return result.scalar_one_or_none()

    async def _update_status(self, document_id: str, status: DocumentStatus) -> None:
        await self.db.execute(
            update(Document)
            .where(Document.id == uuid.UUID(document_id))
            .values(status=status, updated_at=datetime.now(UTC))
        )
        await self.db.commit()

    async def _save_chunks(
        self,
        document_id: str,
        chunks,
        embeddings: list[list[float]],
    ) -> None:
        """Bulk-insert all chunks with embeddings in a single transaction."""
        doc_uuid = uuid.UUID(document_id)
        chunk_records = [
            DocumentChunk(
                id=uuid.uuid4(),
                document_id=doc_uuid,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                char_count=chunk.char_count,
                token_count=chunk.token_count,
                chunk_metadata=chunk.metadata,
                embedding=embeddings[i] if i < len(embeddings) else None,
            )
            for i, chunk in enumerate(chunks)
        ]
        self.db.add_all(chunk_records)
        await self.db.commit()

    async def _update_completion(
        self,
        document_id: str,
        chunk_count: int,
        char_count: int,
        doc_metadata: dict,
    ) -> None:
        await self.db.execute(
            update(Document)
            .where(Document.id == uuid.UUID(document_id))
            .values(
                status=DocumentStatus.COMPLETED,
                chunk_count=chunk_count,
                char_count=char_count,
                doc_metadata=doc_metadata,
                updated_at=datetime.now(UTC),
            )
        )
        await self.db.commit()

    async def _update_failure(self, document_id: str, error: str) -> None:
        await self.db.execute(
            update(Document)
            .where(Document.id == uuid.UUID(document_id))
            .values(
                status=DocumentStatus.FAILED,
                error_message=error[:2000],  # cap to column size
                updated_at=datetime.now(UTC),
            )
        )
        await self.db.commit()
