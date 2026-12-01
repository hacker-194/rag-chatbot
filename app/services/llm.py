"""Small client for Ollama's native HTTP API."""

from functools import lru_cache
from typing import Any

import httpx

from app.core.config import settings

Message = dict[str, str]


class OllamaError(RuntimeError):
    """Raised when Ollama cannot complete a chat or embedding request."""


@lru_cache(maxsize=1)
def get_client() -> httpx.Client:
    """Return a reusable HTTP client for the local Ollama server."""
    return httpx.Client(
        base_url=settings.ollama_base_url.rstrip("/"),
        timeout=settings.ollama_timeout_seconds,
    )


def _post_to_ollama(endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        response = get_client().post(endpoint, json=payload)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPError as exc:
        raise OllamaError(
            "Could not connect to Ollama. Check that Ollama is running and the model is installed."
        ) from exc
    except ValueError as exc:
        raise OllamaError("Ollama returned an invalid response.") from exc


def create_embeddings(
    texts: list[str],
    batch_size: int | None = None,
) -> list[list[float]]:
    """Create embeddings in batches using Ollama's /api/embed endpoint."""
    if not texts:
        return []

    size = settings.embedding_batch_size if batch_size is None else batch_size
    if size < 1:
        raise ValueError("Embedding batch size must be at least 1")

    vectors: list[list[float]] = []

    for start in range(0, len(texts), size):
        batch = texts[start : start + size]
        result = _post_to_ollama(
            "/api/embed",
            {
                "model": settings.embedding_model,
                "input": batch,
                "truncate": True,
                "keep_alive": settings.ollama_keep_alive,
            },
        )

        batch_vectors = result.get("embeddings")
        if not isinstance(batch_vectors, list) or len(batch_vectors) != len(batch):
            raise OllamaError("Ollama returned an unexpected number of embeddings.")

        vectors.extend(batch_vectors)

    return vectors


def get_chat_response(
    messages: list[Message],
    json_mode: bool = False,
    json_schema: dict[str, Any] | None = None,
) -> str:
    """Get a chat response from Ollama's native /api/chat endpoint."""
    payload: dict[str, Any] = {
        "model": settings.chat_model,
        "messages": messages,
        "stream": False,
        "keep_alive": settings.ollama_keep_alive,
        "options": {
            "temperature": 0 if json_mode else 0.2,
            "num_ctx": settings.ollama_context_length,
        },
    }

    if json_schema is not None:
        payload["format"] = json_schema
    elif json_mode:
        payload["format"] = "json"

    result = _post_to_ollama("/api/chat", payload)
    message = result.get("message", {})
    content = message.get("content") if isinstance(message, dict) else None

    if not isinstance(content, str):
        raise OllamaError("Ollama returned an empty or invalid chat response.")

    return content.strip()
