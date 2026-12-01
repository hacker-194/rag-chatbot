import json
from functools import lru_cache

from app.core.config import settings
from app.services.llm import Message


@lru_cache(maxsize=1)
def get_redis_client():
    import redis

    return redis.Redis.from_url(settings.redis_url, decode_responses=True)


def get_history(session_id: str) -> list[Message]:
    key = f"chat:{session_id}"
    items = get_redis_client().lrange(key, -settings.max_history_messages, -1)
    return [json.loads(item) for item in items]


def save_turn(session_id: str, user_message: str, assistant_message: str) -> None:
    key = f"chat:{session_id}"
    client = get_redis_client()
    client.rpush(
        key,
        json.dumps({"role": "user", "content": user_message}),
        json.dumps({"role": "assistant", "content": assistant_message}),
    )
    client.ltrim(key, -settings.max_history_messages, -1)
    client.expire(key, settings.history_ttl_seconds)


def get_booking_draft(session_id: str) -> dict[str, str]:
    raw = get_redis_client().get(f"booking:{session_id}")
    return json.loads(raw) if raw else {}


def save_booking_draft(session_id: str, draft: dict[str, str]) -> None:
    get_redis_client().set(
        f"booking:{session_id}",
        json.dumps(draft),
        ex=settings.history_ttl_seconds,
    )


def clear_booking_draft(session_id: str) -> None:
    get_redis_client().delete(f"booking:{session_id}")
