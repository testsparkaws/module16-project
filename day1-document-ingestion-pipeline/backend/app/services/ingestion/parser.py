import csv
import io
from dataclasses import dataclass, field
from typing import Any

from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ParsedDocument:
    """Result of parsing a raw document file."""
    text: str                              # Full extracted text
    page_count: int = 0                    # Number of pages (PDF)
    metadata: dict[str, Any] = field(default_factory=dict)  # Title, author, etc.
    pages: list[str] = field(default_factory=list)  # Per-page text (for citations)


class DocumentParser:
    """
    Unified parser for all supported document types.
    Extracts clean text and metadata from uploaded files.
    """

    def parse(self, file_bytes: bytes, file_type: str, filename: str) -> ParsedDocument:
        """Dispatch to the appropriate parser by file type."""
        parser_map = {
            "pdf": self._parse_pdf,
            "docx": self._parse_docx,
            "txt": self._parse_text,
            "md": self._parse_text,
            "csv": self._parse_csv,
            "xlsx": self._parse_xlsx,
        }
        parser = parser_map.get(file_type.lower())
        if not parser:
            raise ValueError(f"Unsupported file type: {file_type}")

        logger.info("Parsing document", file_type=file_type, filename=filename)
        result = parser(file_bytes, filename)
        logger.info(
            "Document parsed",
            file_type=file_type,
            char_count=len(result.text),
            page_count=result.page_count,
        )
        return result

    def _parse_pdf(self, file_bytes: bytes, filename: str) -> ParsedDocument:
        """Extract text from PDF using pdfplumber (layout-aware)."""
        import pdfplumber

        pages_text: list[str] = []
        metadata: dict[str, Any] = {}

        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            # Extract document-level metadata
            if pdf.metadata:
                metadata = {
                    k: str(v) for k, v in pdf.metadata.items()
                    if v and k in ("Title", "Author", "Subject", "Creator", "CreationDate")
                }

            for page in pdf.pages:
                text = page.extract_text(x_tolerance=3, y_tolerance=3) or ""
                pages_text.append(text.strip())

        full_text = "\n\n".join(p for p in pages_text if p)
        return ParsedDocument(
            text=full_text,
            page_count=len(pages_text),
            metadata=metadata,
            pages=pages_text,
        )

    def _parse_docx(self, file_bytes: bytes, filename: str) -> ParsedDocument:
        """Extract text from Word documents, preserving paragraph structure."""
        from docx import Document as DocxDocument

        doc = DocxDocument(io.BytesIO(file_bytes))
        paragraphs: list[str] = []

        # Extract core properties (title, author)
        metadata: dict[str, Any] = {}
        try:
            props = doc.core_properties
            if props.title:
                metadata["title"] = props.title
            if props.author:
                metadata["author"] = props.author
        except Exception:
            pass

        # Extract text from paragraphs
        for para in doc.paragraphs:
            text = para.text.strip()
            if text:
                paragraphs.append(text)

        # Also extract text from tables
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    paragraphs.append(row_text)

        full_text = "\n\n".join(paragraphs)
        return ParsedDocument(text=full_text, metadata=metadata)

    def _parse_text(self, file_bytes: bytes, filename: str) -> ParsedDocument:
        """Parse plain text or Markdown files."""
        import chardet
        detected = chardet.detect(file_bytes)
        encoding = detected.get("encoding") or "utf-8"
        text = file_bytes.decode(encoding, errors="replace")
        return ParsedDocument(text=text, page_count=1)

    def _parse_csv(self, file_bytes: bytes, filename: str) -> ParsedDocument:
        """
        Convert CSV to readable text format.
        Headers become column labels; each row becomes a sentence.
        """
        import chardet
        detected = chardet.detect(file_bytes)
        encoding = detected.get("encoding") or "utf-8"
        text_content = file_bytes.decode(encoding, errors="replace")

        reader = csv.DictReader(io.StringIO(text_content))
        rows: list[str] = []
        headers = reader.fieldnames or []

        if headers:
            rows.append(f"Columns: {', '.join(headers)}\n")

        for i, row in enumerate(reader):
            row_text = "; ".join(f"{k}: {v}" for k, v in row.items() if v)
            rows.append(f"Row {i + 1}: {row_text}")

        return ParsedDocument(
            text="\n".join(rows),
            metadata={"row_count": len(rows) - 1, "columns": headers},
        )

    def _parse_xlsx(self, file_bytes: bytes, filename: str) -> ParsedDocument:
        """Convert Excel workbook to text, sheet by sheet."""
        import openpyxl

        wb = openpyxl.load_workbook(io.BytesIO(file_bytes), read_only=True, data_only=True)
        sheets_text: list[str] = []

        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows: list[str] = [f"Sheet: {sheet_name}"]
            for row in ws.iter_rows(values_only=True):
                cells = [str(c) for c in row if c is not None]
                if cells:
                    rows.append(" | ".join(cells))
            sheets_text.append("\n".join(rows))

        return ParsedDocument(
            text="\n\n".join(sheets_text),
            metadata={"sheet_count": len(wb.sheetnames), "sheets": wb.sheetnames},
        )
