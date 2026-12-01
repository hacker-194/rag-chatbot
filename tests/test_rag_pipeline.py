from app.services import rag_pipeline
from app.services.vector_store import SearchResult


def test_answer_question_uses_retrieved_context(monkeypatch) -> None:
    source = SearchResult(
        text="RAG retrieves relevant passages before generating an answer.",
        filename="guide.txt",
        chunk_index=2,
        score=0.91,
    )
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        rag_pipeline,
        "retrieve_documents",
        lambda query: [source],
    )

    def fake_chat(messages):
        captured["messages"] = messages
        return "RAG combines retrieval and generation. [1]"

    monkeypatch.setattr(rag_pipeline, "get_chat_response", fake_chat)

    answer, sources = rag_pipeline.answer_question(
        [{"role": "user", "content": "What is retrieval?"}],
        "Explain it briefly.",
    )

    assert answer == "RAG combines retrieval and generation. [1]"
    assert sources == [source]

    messages = captured["messages"]
    assert "RAG retrieves relevant passages" in messages[0]["content"]
    assert messages[-1] == {
        "role": "user",
        "content": "Explain it briefly.",
    }
