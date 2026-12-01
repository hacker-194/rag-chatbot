from __future__ import annotations

import uuid
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

from app.core.config import settings

if TYPE_CHECKING:
    from qdrant_client import QdrantClient


@dataclass
class SearchResult:
    text: str
    filename: str
    chunk_index: int
    score: float


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    # Keep the import local so tests that mock Qdrant do not need a live server.
    from qdrant_client import QdrantClient

    return QdrantClient(url=settings.qdrant_url)


def save_chunks(
    document_id: int,
    filename: str,
    chunks: list[str],
    vectors: list[list[float]],
    start_index: int = 0,
) -> None:
    """Store chunks and their embeddings in Qdrant."""
    if not chunks or not vectors:
        raise ValueError("There are no chunks to save")
    if len(chunks) != len(vectors):
        raise ValueError("Each chunk must have one embedding")

    from qdrant_client.models import Distance, PointStruct, VectorParams

    client = get_qdrant_client()

    if not client.collection_exists(settings.qdrant_collection):
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=VectorParams(
                size=len(vectors[0]),
                distance=Distance.COSINE,
            ),
        )

    batch_size = settings.qdrant_upsert_batch_size
    if batch_size < 1:
        raise ValueError("Qdrant upsert batch size must be at least 1")

    for batch_start in range(0, len(chunks), batch_size):
        batch_end = min(batch_start + batch_size, len(chunks))
        points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vectors[offset],
                payload={
                    "document_id": document_id,
                    "filename": filename,
                    "chunk_index": start_index + offset,
                    "text": chunks[offset],
                },
            )
            for offset in range(batch_start, batch_end)
        ]

        client.upsert(
            collection_name=settings.qdrant_collection,
            points=points,
            wait=True,
        )


def delete_document_chunks(document_id: int) -> None:
    """Delete vectors belonging to a document whose ingestion failed."""
    client = get_qdrant_client()
    if not client.collection_exists(settings.qdrant_collection):
        return

    from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue

    client.delete(
        collection_name=settings.qdrant_collection,
        points_selector=FilterSelector(
            filter=Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchValue(value=document_id),
                    )
                ]
            )
        ),
        wait=True,
    )


def search_chunks(vector: list[float], limit: int) -> list[SearchResult]:
    """Return the closest document chunks for a query vector."""
    client = get_qdrant_client()
    if not client.collection_exists(settings.qdrant_collection):
        return []

    response = client.query_points(
        collection_name=settings.qdrant_collection,
        query=vector,
        limit=limit,
        with_payload=True,
    )

    results: list[SearchResult] = []

    for point in response.points:
        payload = point.payload or {}
        results.append(
            SearchResult(
                text=str(payload.get("text", "")),
                filename=str(payload.get("filename", "unknown")),
                chunk_index=int(payload.get("chunk_index", 0)),
                score=float(point.score or 0),
            )
        )

    return results
