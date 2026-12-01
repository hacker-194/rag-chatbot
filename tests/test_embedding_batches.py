from app.core.config import settings
from app.services import embedding


def test_embed_chunk_batches_yields_small_batches(monkeypatch) -> None:
    monkeypatch.setattr(settings, "embedding_batch_size", 2)
    calls: list[list[str]] = []

    def fake_create_embeddings(texts: list[str], batch_size: int | None = None) -> list[list[float]]:
        calls.append(texts)
        assert batch_size == len(texts)
        return [[float(len(calls)), float(index)] for index, _ in enumerate(texts)]

    monkeypatch.setattr(embedding, "create_embeddings", fake_create_embeddings)

    batches = list(embedding.embed_chunk_batches(["one", "two", "three", "four", "five"]))

    assert [start for start, _, _ in batches] == [0, 2, 4]
    assert [texts for _, texts, _ in batches] == [
        ["one", "two"],
        ["three", "four"],
        ["five"],
    ]
    assert len(calls) == 3
    assert all(len(vectors) == len(texts) for _, texts, vectors in batches)
