from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "Palm Mind RAG API"

    # Ollama runs locally and does not need an API key.
    ollama_base_url: str = "http://localhost:11434"
    chat_model: str = "qwen2.5:3b-instruct"
    embedding_model: str = "nomic-embed-text"
    ollama_timeout_seconds: int = 180
    ollama_context_length: int = 4096
    ollama_keep_alive: str = "10m"

    # Keep embedding batches modest for machines with limited GPU memory.
    embedding_batch_size: int = Field(default=32, gt=0)
    qdrant_upsert_batch_size: int = Field(default=128, gt=0)

    database_url: str = "sqlite:///./data/app.db"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "documents"
    redis_url: str = "redis://localhost:6379/0"

    top_k: int = 4
    max_history_messages: int = 10
    history_ttl_seconds: int = 3600
    max_upload_size: int = 10 * 1024 * 1024


settings = Settings()
