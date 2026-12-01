from typing import Any

from app.services import llm


def test_create_embeddings_uses_ollama_api(monkeypatch) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_post(endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        calls.append((endpoint, payload))
        return {"embeddings": [[0.1, 0.2], [0.3, 0.4]]}

    monkeypatch.setattr(llm, "_post_to_ollama", fake_post)

    vectors = llm.create_embeddings(["first text", "second text"])

    assert vectors == [[0.1, 0.2], [0.3, 0.4]]
    assert calls[0][0] == "/api/embed"
    assert calls[0][1]["model"] == llm.settings.embedding_model


def test_chat_uses_native_ollama_endpoint(monkeypatch) -> None:
    captured: dict[str, Any] = {}

    def fake_post(endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        captured["endpoint"] = endpoint
        captured["payload"] = payload
        return {"message": {"content": "Hello from local Ollama."}}

    monkeypatch.setattr(llm, "_post_to_ollama", fake_post)

    answer = llm.get_chat_response(
        [{"role": "user", "content": "Say hello."}],
        json_mode=True,
        json_schema={"type": "object", "properties": {"answer": {"type": "string"}}},
    )

    assert answer == "Hello from local Ollama."
    assert captured["endpoint"] == "/api/chat"
    assert captured["payload"]["model"] == llm.settings.chat_model
    assert captured["payload"]["format"]["type"] == "object"


def test_create_embeddings_splits_large_input_into_batches(monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_post(endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        assert endpoint == "/api/embed"
        batch = payload["input"]
        calls.append(batch)
        return {"embeddings": [[float(len(calls)), float(index)] for index, _ in enumerate(batch)]}

    monkeypatch.setattr(llm, "_post_to_ollama", fake_post)

    vectors = llm.create_embeddings(["a", "b", "c", "d", "e"], batch_size=2)

    assert len(vectors) == 5
    assert [len(batch) for batch in calls] == [2, 2, 1]
