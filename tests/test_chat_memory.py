from __future__ import annotations

from typing import Any

from app.core import config
from app.services import chat_memory


class FakeRedis:
    def __init__(self) -> None:
        self.lists: dict[str, list[str]] = {}
        self.values: dict[str, str] = {}
        self.expirations: dict[str, int] = {}

    def lrange(self, key: str, start: int, end: int) -> list[str]:
        values = self.lists.get(key, [])
        left = max(len(values) + start, 0) if start < 0 else start
        right = len(values) + end if end < 0 else end
        return values[left : right + 1]

    def rpush(self, key: str, *values: str) -> int:
        self.lists.setdefault(key, []).extend(values)
        return len(self.lists[key])

    def ltrim(self, key: str, start: int, end: int) -> None:
        values = self.lists.get(key, [])
        left = max(len(values) + start, 0) if start < 0 else start
        right = len(values) + end if end < 0 else end
        self.lists[key] = values[left : right + 1]

    def expire(self, key: str, seconds: int) -> None:
        self.expirations[key] = seconds

    def get(self, key: str) -> str | None:
        return self.values.get(key)

    def set(self, key: str, value: str, ex: int | None = None) -> None:
        self.values[key] = value
        if ex is not None:
            self.expirations[key] = ex

    def delete(self, key: str) -> None:
        self.values.pop(key, None)


def test_save_turn_and_read_history(monkeypatch: Any) -> None:
    fake_redis = FakeRedis()
    monkeypatch.setattr(chat_memory, "get_redis_client", lambda: fake_redis)
    monkeypatch.setattr(config.settings, "max_history_messages", 4)
    monkeypatch.setattr(config.settings, "history_ttl_seconds", 900)

    chat_memory.save_turn("session-1", "Hello", "Hi there.")
    chat_memory.save_turn("session-1", "What is RAG?", "It combines retrieval and generation.")

    assert chat_memory.get_history("session-1") == [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there."},
        {"role": "user", "content": "What is RAG?"},
        {"role": "assistant", "content": "It combines retrieval and generation."},
    ]
    assert fake_redis.expirations["chat:session-1"] == 900


def test_booking_draft_can_be_saved_and_cleared(monkeypatch: Any) -> None:
    fake_redis = FakeRedis()
    monkeypatch.setattr(chat_memory, "get_redis_client", lambda: fake_redis)

    draft = {
        "name": "Alex Example",
        "email": "alex@example.com",
    }

    chat_memory.save_booking_draft("session-2", draft)
    assert chat_memory.get_booking_draft("session-2") == draft

    chat_memory.clear_booking_draft("session-2")
    assert chat_memory.get_booking_draft("session-2") == {}
