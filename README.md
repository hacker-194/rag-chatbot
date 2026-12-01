# RAG Interview Assistant

FastAPI backend with two REST APIs for document ingestion and conversational RAG with interview booking.

## Tech Stack

- **FastAPI** - REST API
- **Ollama** - Local LLM (qwen2.5:3b-instruct) and embeddings (nomic-embed-text)
- **Qdrant** - Vector storage
- **SQLite + SQLAlchemy** - Document metadata and bookings
- **Redis** - Chat history and booking drafts
- **PyPDF** - PDF text extraction

## Project Structure

```
rag-interview-assistant/
├── app/
│   ├── main.py
│   ├── api/           # ingestion.py, conversation.py
│   ├── core/          # config.py
│   ├── services/      # chunking, embeddings, RAG, booking, etc.
│   ├── database/      # models, connection, repository
│   └── schemas/       # Pydantic models
├── tests/
├── .env.example
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Requirements

- Python 3.10+
- Docker & Docker Compose
- Ollama running locally

```bash
ollama pull qwen2.5:3b-instruct
ollama pull nomic-embed-text
```

## Run Locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
docker compose up -d qdrant redis
uvicorn app.main:app --reload
```

API docs at http://localhost:8000/docs

## API Endpoints

### 1. Document Ingestion
```
POST /api/v1/documents/upload
```
Upload PDF/TXT, choose chunking strategy (`fixed_size` or `recursive`), chunk size, overlap.

### 2. Conversational RAG + Booking
```
POST /api/v1/chat
```
```json
{"session_id": "user-123", "message": "What is this document about?"}
```
Multi-turn conversations with Redis memory. Say "I want to book an interview" and provide name, email, date, time - the LLM extracts details and saves to SQLite.

## Run Tests

```bash
pytest -q
```

14 unit tests covering chunking, booking validation, embeddings, and vector store.

## Docker Compose

```bash
docker compose up -d
```

Includes Qdrant, Redis, and the API. Ollama runs on host at `host.docker.internal:11434`.
