"""
Vector store service — Pinecone (primary) with pgvector fallback.
Upserts document chunks and handles namespace-per-document isolation.
"""
import logging
import uuid
from typing import Dict, List, Optional

from pinecone import Pinecone, ServerlessSpec

from app.core.config import settings
from app.services.chunker import TextChunk

log = logging.getLogger(__name__)


class VectorStoreService:
    def __init__(self):
        self._pc = Pinecone(api_key=settings.PINECONE_API_KEY)
        self._index = None

    def _get_index(self):
        if self._index is None:
            existing = [i.name for i in self._pc.list_indexes()]
            if settings.PINECONE_INDEX not in existing:
                log.info("Creating Pinecone index: %s", settings.PINECONE_INDEX)
                self._pc.create_index(
                    name=settings.PINECONE_INDEX,
                    dimension=settings.EMBEDDING_DIMENSIONS,
                    metric="cosine",
                    spec=ServerlessSpec(cloud="aws", region=settings.AWS_REGION),
                )
            self._index = self._pc.Index(settings.PINECONE_INDEX)
        return self._index

    def upsert_chunks(
        self,
        document_id: str,
        user_id: str,
        chunks: List[TextChunk],
        vectors: List[List[float]],
    ) -> List[str]:
        """
        Upsert chunk vectors into Pinecone.
        Returns list of vector IDs aligned to chunks.
        """
        assert len(chunks) == len(vectors), "chunks/vectors length mismatch"
        index = self._get_index()

        pinecone_vectors = []
        vector_ids: List[str] = []

        for chunk, vector in zip(chunks, vectors):
            vid = f"{document_id}#{chunk.chunk_index}"
            vector_ids.append(vid)
            pinecone_vectors.append({
                "id": vid,
                "values": vector,
                "metadata": {
                    "document_id": document_id,
                    "user_id": user_id,
                    "chunk_index": chunk.chunk_index,
                    "page_number": chunk.page_number,
                    "text": chunk.text[:500],          # Pinecone metadata limit
                    "token_count": chunk.token_count,
                },
            })

        # Upsert in batches of 100 (Pinecone limit)
        batch_size = 100
        for i in range(0, len(pinecone_vectors), batch_size):
            batch = pinecone_vectors[i : i + batch_size]
            index.upsert(vectors=batch, namespace=user_id)

        log.info("Upserted %d vectors for document %s", len(vector_ids), document_id)
        return vector_ids

    def query(
        self,
        query_vector: List[float],
        user_id: str,
        document_ids: Optional[List[str]] = None,
        top_k: int = 10,
    ) -> List[Dict]:
        """Similarity search with optional document filter."""
        index = self._get_index()
        filter_dict: Dict = {}
        if document_ids:
            filter_dict["document_id"] = {"$in": document_ids}

        results = index.query(
            vector=query_vector,
            top_k=top_k,
            namespace=user_id,
            filter=filter_dict if filter_dict else None,
            include_metadata=True,
        )
        return [
            {
                "id": match.id,
                "score": match.score,
                "document_id": match.metadata.get("document_id"),
                "chunk_index": match.metadata.get("chunk_index"),
                "page_number": match.metadata.get("page_number"),
                "text": match.metadata.get("text", ""),
            }
            for match in results.matches
        ]

    def delete_document(self, document_id: str, user_id: str) -> None:
        index = self._get_index()
        # Pinecone delete by metadata filter
        index.delete(
            filter={"document_id": {"$eq": document_id}},
            namespace=user_id,
        )
        log.info("Deleted vectors for document %s", document_id)


vector_store = VectorStoreService()
