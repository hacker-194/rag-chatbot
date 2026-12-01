import pytest

from app.schemas.document import ChunkingStrategy
from app.services.chunking import chunk_text

TEXT = (
    "Chunking splits long documents into smaller pieces. "
    "Each piece is embedded and stored in a vector database. "
    "At question time the closest pieces are sent to the language model. "
    "Redis keeps the chat history between messages. "
    "Interviews can be booked by chatting with the assistant."
)


@pytest.mark.parametrize("strategy", list(ChunkingStrategy))
def test_chunks_stay_within_the_requested_size(strategy: ChunkingStrategy) -> None:
    chunks = chunk_text(TEXT, strategy, chunk_size=120, overlap=30)
    assert chunks
    assert all(len(chunk) <= 120 for chunk in chunks)


@pytest.mark.parametrize("strategy", list(ChunkingStrategy))
def test_chunking_keeps_all_words(strategy: ChunkingStrategy) -> None:
    chunks = chunk_text(TEXT, strategy, chunk_size=120, overlap=30)
    words = {word.strip(".,!?;") for chunk in chunks for word in chunk.split()}
    original_words = {word.strip(".,!?;") for word in TEXT.split()}
    assert original_words <= words


def test_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValueError):
        chunk_text(TEXT, ChunkingStrategy.fixed_size, chunk_size=100, overlap=100)


def test_empty_text_returns_no_chunks() -> None:
    assert chunk_text("   ", ChunkingStrategy.recursive) == []
