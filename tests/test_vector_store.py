from types import ModuleType, SimpleNamespace

from app.core.config import settings
from app.services import vector_store


def test_save_chunks_splits_qdrant_upserts_and_keeps_chunk_indexes(monkeypatch) -> None:
    calls: list[list[object]] = []

    class FakePoint:
        def __init__(self, **values: object) -> None:
            self.values = values

    class FakeClient:
        def collection_exists(self, name: str) -> bool:
            return True

        def create_collection(self, **kwargs: object) -> None:
            raise AssertionError("The collection already exists")

        def upsert(self, **kwargs: object) -> None:
            calls.append(kwargs["points"])

    fake_models = ModuleType("qdrant_client.models")
    fake_models.Distance = SimpleNamespace(COSINE="cosine")
    fake_models.PointStruct = FakePoint
    fake_models.VectorParams = lambda **kwargs: kwargs

    monkeypatch.setitem(__import__("sys").modules, "qdrant_client.models", fake_models)
    monkeypatch.setattr(vector_store, "get_qdrant_client", lambda: FakeClient())
    monkeypatch.setattr(settings, "qdrant_upsert_batch_size", 2)

    vector_store.save_chunks(
        document_id=9,
        filename="large.pdf",
        chunks=["first", "second", "third"],
        vectors=[[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
        start_index=10,
    )

    assert [len(batch) for batch in calls] == [2, 1]
    stored_indexes = [point.values["payload"]["chunk_index"] for batch in calls for point in batch]
    assert stored_indexes == [10, 11, 12]
