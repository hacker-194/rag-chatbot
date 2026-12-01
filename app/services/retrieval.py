from app.core.config import settings
from app.services.embedding import embed_question
from app.services.vector_store import SearchResult, search_chunks


def retrieve_documents(question: str) -> list[SearchResult]:
    """Find the document chunks that are most similar to the question."""
    question_vector = embed_question(question)
    return search_chunks(question_vector, settings.top_k)
