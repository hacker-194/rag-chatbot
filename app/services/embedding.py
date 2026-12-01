import logging
from collections.abc import Iterator

from app.core.config import settings
from app.services.llm import create_embeddings

logger = logging.getLogger(__name__)


def embed_chunk_batches(
    chunks: list[str],
) -> Iterator[tuple[int, list[str], list[list[float]]]]:
    """Yield (start index, text batch, vector batch) without keeping all vectors in memory."""
    batch_size = settings.embedding_batch_size
    if batch_size < 1:
        raise ValueError("Embedding batch size must be at least 1")

    total_batches = (len(chunks) + batch_size - 1) // batch_size

    for batch_number, start in enumerate(range(0, len(chunks), batch_size), start=1):
        batch = chunks[start : start + batch_size]
        logger.info("Sending embedding batch %s/%s (%s chunks) to Ollama", batch_number, total_batches, len(batch))
        vectors = create_embeddings(batch, batch_size=len(batch))
        logger.info("Finished embedding batch %s/%s", batch_number, total_batches)
        if len(vectors) != len(batch):
            raise RuntimeError("The embedding service returned an incomplete batch")
        yield start, batch, vectors


def embed_question(question: str) -> list[float]:
    vectors = create_embeddings([question], batch_size=1)
    if not vectors:
        raise ValueError("Could not create an embedding for the question")
    return vectors[0]
