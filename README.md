# RAG Interview Assistant

This repository contains a backend-only RAG application built with FastAPI. It accepts PDF and TXT files, indexes their contents, answers questions about the uploaded documents, keeps conversation history, and collects interview booking details through chat.

The application uses local Ollama models for generation and embeddings. Qdrant stores document vectors, Redis stores chat history and unfinished booking details, and SQLite stores document and booking records.

## Stack

- **FastAPI** – REST API
- **Ollama** – local chat and embedding models
- **Qdrant** – vector storage and similarity search
- **Redis** – conversation history and booking drafts
- **SQLite and SQLAlchemy** – document metadata and interview bookings
- **PyPDF** – PDF text extraction
- **Pytest** – unit tests

The default chat model is `qwen2.5:3b-instruct`. The embedding model is `nomic-embed-text`. Both are served locally by Ollama, so the project does not require an OpenAI API key or another paid model API.

## Project layout

```text
rag-interview-assistant/
├── app/
│   ├── api/
│   │   ├── ingestion.py
│   │   └── conversation.py
│   ├── core/
│   │   └── config.py
│   ├── database/
│   │   ├── connection.py
│   │   ├── models.py
│   │   └── repository.py
│   ├── schemas/
│   │   ├── document.py
│   │   ├── chat.py
│   │   └── booking.py
│   ├── services/
│   │   ├── document_loader.py
│   │   ├── chunking.py
│   │   ├── embedding.py
│   │   ├── llm.py
│   │   ├── vector_store.py
│   │   ├── retrieval.py
│   │   ├── rag_pipeline.py
│   │   ├── chat_memory.py
│   │   └── interview_booking.py
│   └── main.py
├── tests/
├── data/
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

The API routes handle request validation and responses. The service modules contain document extraction, chunking, embeddings, vector search, RAG, memory, and booking logic. Database access is kept in the database package.

## Requirements

- Python 3.10 or newer
- Docker and Docker Compose
- Ollama installed and running

Pull the two models before starting the API:

```bash
ollama pull qwen2.5:3b-instruct
ollama pull nomic-embed-text
```

Check that Ollama is available:

```bash
ollama list
curl http://localhost:11434/api/tags
```

## Run locally

Run these commands from the repository directory:

```bash
python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
mkdir -p data

docker compose up -d qdrant redis
uvicorn app.main:app --reload
```

The API will be available at `http://127.0.0.1:8000`. FastAPI's interactive API documentation is at `http://127.0.0.1:8000/docs`.

Qdrant and Redis run in Docker. The FastAPI application and Ollama run on the host in this setup. The default SQL database is SQLite at `data/app.db`; its tables are created when the application starts.

## Configuration

Copy `.env.example` to `.env`. The main settings are:

| Setting | Purpose | Default |
|---|---|---|
| `OLLAMA_BASE_URL` | Ollama server | `http://localhost:11434` |
| `CHAT_MODEL` | Chat and booking extraction model | `qwen2.5:3b-instruct` |
| `EMBEDDING_MODEL` | Embedding model | `nomic-embed-text` |
| `QDRANT_URL` | Qdrant server | `http://localhost:6333` |
| `REDIS_URL` | Redis server | `redis://localhost:6379/0` |
| `TOP_K` | Number of chunks retrieved | `4` |
| `MAX_UPLOAD_SIZE` | Maximum upload size in bytes | `10485760` |

Document embeddings are sent to Ollama in batches. Qdrant writes are also batched so the application does not need to hold every vector for a large document in memory. The batch sizes can be changed with `EMBEDDING_BATCH_SIZE` and `QDRANT_UPSERT_BATCH_SIZE`.

If you change the embedding model, recreate the Qdrant collection and upload the documents again. Models can produce vectors with different dimensions, and vectors from different embedding spaces should not be mixed.

## API 1: Document ingestion

**Endpoint:** `POST /api/v1/documents/upload`

The request uses multipart form data:

| Field | Description | Default |
|---|---|---|
| `file` | PDF or TXT file | Required |
| `chunking_strategy` | `fixed_size` or `recursive` | `recursive` |
| `chunk_size` | Maximum chunk length in characters | `800` |
| `chunk_overlap` | Number of overlapping characters | `100` |

Example:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/documents/upload \
  -F "file=@data/palm_mind_overview.txt" \
  -F "chunking_strategy=recursive" \
  -F "chunk_size=500" \
  -F "chunk_overlap=80"
```

The endpoint extracts text, applies the selected chunking strategy, creates embeddings, stores vectors and their payloads in Qdrant, and saves document metadata in SQLite.

Uploaded document records can be listed with:

```bash
curl http://127.0.0.1:8000/api/v1/documents
```

## API 2: Conversational RAG and interview booking

**Endpoint:** `POST /api/v1/chat`

Example request:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"candidate-001","message":"What is this document about?"}'
```

Use the same `session_id` for messages in the same conversation. Redis stores the recent user and assistant messages. The RAG service embeds the question, searches Qdrant, and sends the retrieved passages and conversation history to the chat model. The response includes the answer and the source chunks.

The same chat endpoint handles interview booking. A user can start by saying:

```text
I would like to book an interview.
```

The assistant asks for any missing details: name, email, date, and time. The LLM extracts details from the conversation, Pydantic validates them, and the completed booking is saved in SQLite. Incomplete details are kept in Redis while the conversation is in progress.

The booking flow records the requested date and time. It does not check calendar availability, send invitations, or prevent two users from requesting the same time.

## How the RAG flow works

1. The user uploads a PDF or TXT file.
2. The loader extracts and cleans the text.
3. The selected chunking strategy splits the text.
4. Ollama creates an embedding for each chunk.
5. Qdrant stores each vector with its document ID, filename, chunk index, and text.
6. For a question, the API embeds the query and retrieves the closest chunks.
7. The retrieved text and recent chat history are passed to the local chat model.
8. The answer and source information are returned, and the turn is stored in Redis.

The retrieval and prompt construction are implemented in the project; it does not use LangChain's `RetrievalQAChain`, FAISS, or Chroma.

## Tests

Run the unit tests with:

```bash
pytest -q
```

The tests cover chunking, booking field validation, embedding batches, the Ollama client, and Qdrant write batching. They use mocks for external services, so Ollama, Qdrant, and Redis do not need to be running for the unit test suite.

## Current limitations

- Scanned PDFs without selectable text are not processed because OCR is not included.
- Interview bookings are stored, but there is no calendar integration or availability check.
- Redis must be running for chat history and incomplete booking details.
- SQLite is used for this prototype. There is no database migration setup yet.
