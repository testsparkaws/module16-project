"""
Day 1 Tests — Document Ingestion Pipeline
"""
import io
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app
from app.services.ingestion.parser import DocumentParser
from app.services.ingestion.chunker import DocumentChunker


# ── Parser Tests ─────────────────────────────────────────────────────

class TestDocumentParser:
    def setup_method(self):
        self.parser = DocumentParser()

    def test_parse_txt(self):
        text = "Hello world. This is a test document."
        result = self.parser.parse(text.encode(), "txt", "test.txt")
        assert result.text == text
        assert result.page_count == 1

    def test_parse_markdown(self):
        content = "# Title\n\nParagraph with **bold** text."
        result = self.parser.parse(content.encode(), "md", "test.md")
        assert "Title" in result.text

    def test_unsupported_type_raises(self):
        with pytest.raises(ValueError, match="Unsupported file type"):
            self.parser.parse(b"data", "exe", "virus.exe")


# ── Chunker Tests ────────────────────────────────────────────────────

class TestDocumentChunker:
    def setup_method(self):
        self.chunker = DocumentChunker(chunk_size=200, chunk_overlap=20)

    def test_chunks_long_text(self):
        from app.services.ingestion.parser import ParsedDocument
        long_text = "This is a sentence. " * 100
        parsed = ParsedDocument(text=long_text, page_count=1)
        chunks = self.chunker.chunk(parsed, str(uuid.uuid4()))
        assert len(chunks) > 1
        for c in chunks:
            assert len(c.content) <= 250  # some tolerance

    def test_empty_text_returns_no_chunks(self):
        from app.services.ingestion.parser import ParsedDocument
        parsed = ParsedDocument(text="   ", page_count=0)
        chunks = self.chunker.chunk(parsed, str(uuid.uuid4()))
        assert chunks == []

    def test_chunk_has_required_fields(self):
        from app.services.ingestion.parser import ParsedDocument
        parsed = ParsedDocument(text="Short text for testing.", page_count=1)
        chunks = self.chunker.chunk(parsed, str(uuid.uuid4()))
        assert len(chunks) >= 1
        c = chunks[0]
        assert c.chunk_index == 0
        assert c.char_count > 0
        assert c.token_count > 0


# ── API Integration Tests ─────────────────────────────────────────────

@pytest.mark.asyncio
async def test_health_endpoint():
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.get("/api/v1/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_upload_invalid_file_type():
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post(
            "/api/v1/documents/upload",
            files={"file": ("malware.exe", b"MZ\x90", "application/octet-stream")},
        )
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_upload_file_too_large():
    big_content = b"x" * (60 * 1024 * 1024)  # 60 MB > 50 MB limit
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post(
            "/api/v1/documents/upload",
            files={"file": ("big.pdf", big_content, "application/pdf")},
        )
    assert resp.status_code == 413


@pytest.mark.asyncio
async def test_get_nonexistent_document():
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.get(f"/api/v1/documents/{uuid.uuid4()}")
    assert resp.status_code == 404
