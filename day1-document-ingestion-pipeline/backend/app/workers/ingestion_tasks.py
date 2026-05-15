"""
Celery tasks for the full ingestion pipeline:
  download → parse → chunk → embed → index → update DB
"""
import asyncio
import logging
import uuid
from typing import Optional

from celery import Task
from sqlalchemy import update

from app.core.database import AsyncSessionLocal
from app.models.document import Document, DocumentChunk, DocumentStatus
from app.services.chunker import text_chunker
from app.services.embedder import embedding_service
from app.services.parser import document_parser
from app.services.storage import storage_service
from app.services.vector_store import vector_store
from app.workers.celery_app import celery_app

log = logging.getLogger(__name__)


def run_async(coro):
    """Run an async coroutine from a sync Celery task."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


class IngestionTask(Task):
    """Base task with error handling that marks doc as FAILED."""
    abstract = True

    def on_failure(self, exc, task_id, args, kwargs, einfo):
        document_id = kwargs.get("document_id") or (args[0] if args else None)
        if document_id:
            run_async(_mark_failed(document_id, str(exc)))
        super().on_failure(exc, task_id, args, kwargs, einfo)


async def _set_status(document_id: str, status: str, **kwargs):
    async with AsyncSessionLocal() as db:
        await db.execute(
            update(Document)
            .where(Document.id == uuid.UUID(document_id))
            .values(status=status, **kwargs)
        )
        await db.commit()


async def _mark_failed(document_id: str, error: str):
    await _set_status(document_id, DocumentStatus.FAILED, error_msg=error[:2048])


@celery_app.task(
    bind=True,
    base=IngestionTask,
    name="app.workers.ingestion_tasks.ingest_document",
    max_retries=3,
    default_retry_delay=30,
)
def ingest_document(self, document_id: str, s3_key: str, filename: str, user_id: str):
    """
    Full ingestion pipeline for a single document.
    Steps: download → parse → chunk → embed → index → persist chunks
    """
    log.info("[%s] Starting ingestion for %s", document_id, filename)

    try:
        # ── 1. Download from S3 ──────────────────────────────────────────────
        run_async(_set_status(document_id, DocumentStatus.PARSING))
        file_bytes = run_async(storage_service.download_file(s3_key))
        log.info("[%s] Downloaded %d bytes", document_id, len(file_bytes))

        # ── 2. Parse ─────────────────────────────────────────────────────────
        parse_result = document_parser.parse(file_bytes, filename)
        run_async(_set_status(
            document_id, DocumentStatus.CHUNKING,
            page_count=parse_result.page_count,
            word_count=parse_result.word_count,
            meta={"title": parse_result.title, "author": parse_result.author},
        ))

        # ── 3. Chunk ──────────────────────────────────────────────────────────
        chunks = text_chunker.chunk_document(parse_result)
        if not chunks:
            raise ValueError("Document produced no text chunks after parsing")

        run_async(_set_status(document_id, DocumentStatus.EMBEDDING))

        # ── 4. Embed ──────────────────────────────────────────────────────────
        vectors = run_async(embedding_service.embed_chunks(chunks))

        run_async(_set_status(document_id, DocumentStatus.INDEXING))

        # ── 5. Index in Pinecone ──────────────────────────────────────────────
        vector_ids = vector_store.upsert_chunks(document_id, user_id, chunks, vectors)

        # ── 6. Persist chunks to PostgreSQL ───────────────────────────────────
        run_async(_persist_chunks(document_id, chunks, vector_ids))

        # ── 7. Mark ready ─────────────────────────────────────────────────────
        run_async(_set_status(document_id, DocumentStatus.READY))
        log.info("[%s] Ingestion complete — %d chunks indexed", document_id, len(chunks))

    except Exception as exc:
        log.exception("[%s] Ingestion failed: %s", document_id, exc)
        raise self.retry(exc=exc)


async def _persist_chunks(document_id: str, chunks, vector_ids):
    async with AsyncSessionLocal() as db:
        db_chunks = [
            DocumentChunk(
                document_id=uuid.UUID(document_id),
                chunk_index=c.chunk_index,
                text=c.text,
                token_count=c.token_count,
                page_number=c.page_number,
                vector_id=vector_ids[i],
                meta=c.meta,
            )
            for i, c in enumerate(chunks)
        ]
        db.add_all(db_chunks)
        await db.commit()
