import asyncio
from typing import Any

import openai
from openai import AsyncOpenAI

from app.core.config import get_settings
from app.core.exceptions import EmbeddingError
from app.core.logging import get_logger
from app.services.ingestion.chunker import TextChunk

settings = get_settings()
logger = get_logger(__name__)

# Embed at most this many chunks per API call
EMBED_BATCH_SIZE = 100
# Max retries on transient failures
MAX_RETRIES = 3
RETRY_DELAY = 1.0  # seconds


class EmbeddingService:
    """
    Generates vector embeddings using OpenAI's embedding API.
    Features:
    - Batched requests (100 chunks per call = fewer API round trips)
    - Exponential backoff retry on rate limits
    - Async parallel batches for large documents
    """

    def __init__(self):
        self._client = AsyncOpenAI(api_key=settings.openai_api_key)
        self._model = settings.openai_embedding_model
        self._dimensions = settings.openai_embedding_dimensions

    async def embed_chunks(self, chunks: list[TextChunk]) -> list[list[float]]:
        """
        Embed all chunks and return a list of embedding vectors,
        one per chunk, in the same order.
        """
        if not chunks:
            return []

        texts = [chunk.content for chunk in chunks]

        # Split into batches to respect API limits
        batches = [
            texts[i: i + EMBED_BATCH_SIZE]
            for i in range(0, len(texts), EMBED_BATCH_SIZE)
        ]

        logger.info(
            "Embedding chunks",
            total_chunks=len(chunks),
            batch_count=len(batches),
            model=self._model,
        )

        # Embed batches concurrently (up to 5 in parallel)
        semaphore = asyncio.Semaphore(5)
        tasks = [self._embed_batch_with_semaphore(batch, semaphore) for batch in batches]
        batch_results = await asyncio.gather(*tasks)

        # Flatten batch results back to a single list
        embeddings: list[list[float]] = []
        for batch_embeddings in batch_results:
            embeddings.extend(batch_embeddings)

        logger.info("Embedding complete", embedding_count=len(embeddings))
        return embeddings

    async def _embed_batch_with_semaphore(
        self, texts: list[str], semaphore: asyncio.Semaphore
    ) -> list[list[float]]:
        async with semaphore:
            return await self._embed_batch(texts)

    async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a single batch with exponential backoff retry."""
        last_error: Exception | None = None

        for attempt in range(MAX_RETRIES):
            try:
                response = await self._client.embeddings.create(
                    model=self._model,
                    input=texts,
                    dimensions=self._dimensions,
                )
                # Sort by index to ensure order matches input
                sorted_data = sorted(response.data, key=lambda x: x.index)
                return [item.embedding for item in sorted_data]

            except openai.RateLimitError as e:
                wait = RETRY_DELAY * (2 ** attempt)
                logger.warning(
                    "Rate limited, retrying",
                    attempt=attempt + 1,
                    wait_seconds=wait,
                )
                await asyncio.sleep(wait)
                last_error = e

            except openai.APIError as e:
                logger.error("OpenAI API error", error=str(e))
                last_error = e
                if attempt < MAX_RETRIES - 1:
                    await asyncio.sleep(RETRY_DELAY)

        raise EmbeddingError(f"Failed after {MAX_RETRIES} attempts: {last_error}")

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single query string for similarity search."""
        results = await self._embed_batch([query])
        return results[0]


# Singleton
_embedding_service: EmbeddingService | None = None


def get_embedding_service() -> EmbeddingService:
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service
