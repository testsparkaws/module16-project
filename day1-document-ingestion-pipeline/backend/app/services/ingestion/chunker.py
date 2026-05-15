from dataclasses import dataclass, field
from typing import Any

from app.core.config import get_settings
from app.core.logging import get_logger
from app.services.ingestion.parser import ParsedDocument

settings = get_settings()
logger = get_logger(__name__)


@dataclass
class TextChunk:
    """A single chunk ready for embedding."""
    content: str
    chunk_index: int
    char_count: int
    token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


class DocumentChunker:
    """
    Splits parsed document text into overlapping chunks.
    Supports three strategies:
    - recursive:  LangChain RecursiveCharacterTextSplitter (default, best for most docs)
    - sentence:   Split on sentence boundaries (better citation accuracy)
    - semantic:   Merge sentences by embedding similarity (Day 3+)
    """

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        strategy: str | None = None,
    ):
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self.strategy = strategy or settings.chunk_strategy

    def chunk(self, parsed: ParsedDocument, document_id: str) -> list[TextChunk]:
        """Chunk a parsed document using the configured strategy."""
        logger.info(
            "Chunking document",
            document_id=document_id,
            strategy=self.strategy,
            text_length=len(parsed.text),
        )

        strategy_map = {
            "recursive": self._recursive_chunk,
            "sentence": self._sentence_chunk,
            "semantic": self._recursive_chunk,  # Semantic replaced in Day 3
        }
        chunker_fn = strategy_map.get(self.strategy, self._recursive_chunk)
        raw_chunks = chunker_fn(parsed.text)

        chunks: list[TextChunk] = []
        for i, text in enumerate(raw_chunks):
            text = text.strip()
            if not text:
                continue

            # Estimate page number for citation metadata
            page_num = self._estimate_page(i, len(raw_chunks), parsed.page_count)

            chunks.append(TextChunk(
                content=text,
                chunk_index=i,
                char_count=len(text),
                token_count=self._estimate_tokens(text),
                metadata={
                    "page": page_num,
                    "strategy": self.strategy,
                    "chunk_size": self.chunk_size,
                },
            ))

        logger.info(
            "Chunking complete",
            document_id=document_id,
            chunk_count=len(chunks),
        )
        return chunks

    def _recursive_chunk(self, text: str) -> list[str]:
        """
        LangChain's RecursiveCharacterTextSplitter.
        Tries to split on paragraph → sentence → word boundaries.
        Best general-purpose chunker.
        """
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
        )
        return splitter.split_text(text)

    def _sentence_chunk(self, text: str) -> list[str]:
        """
        Split on sentence boundaries, then aggregate up to chunk_size.
        Better citation accuracy than recursive splitting.
        """
        import re

        # Simple sentence splitter (NLTK would be more accurate in production)
        sentence_endings = re.compile(r'(?<=[.!?])\s+')
        sentences = sentence_endings.split(text)

        chunks: list[str] = []
        current_chunk: list[str] = []
        current_len = 0

        for sentence in sentences:
            sentence_len = len(sentence)

            if current_len + sentence_len > self.chunk_size and current_chunk:
                # Emit the current chunk
                chunks.append(" ".join(current_chunk))
                # Keep overlap sentences
                overlap_chars = 0
                overlap_sents: list[str] = []
                for s in reversed(current_chunk):
                    overlap_chars += len(s)
                    overlap_sents.insert(0, s)
                    if overlap_chars >= self.chunk_overlap:
                        break
                current_chunk = overlap_sents
                current_len = sum(len(s) for s in current_chunk)

            current_chunk.append(sentence)
            current_len += sentence_len

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """Rough token count estimate: ~4 characters per token (GPT-4 average)."""
        return max(1, len(text) // 4)

    @staticmethod
    def _estimate_page(chunk_idx: int, total_chunks: int, page_count: int) -> int:
        """Estimate which page a chunk came from based on its position."""
        if page_count <= 0:
            return 1
        return max(1, round((chunk_idx / max(total_chunks - 1, 1)) * page_count))
