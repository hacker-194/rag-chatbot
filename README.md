# RAG Interview Assistant

A backend-only RAG application built with FastAPI. It can read PDF and TXT files, answer questions about uploaded documents, remember a conversation, and collect interview booking details.

The project uses **Ollama's native local API** for both chat responses and embeddings. It does not use an OpenAI SDK, an OpenAI API key, or a paid AI service.

## Technology

- FastAPI for the REST API
- Ollama for local text generation and embeddings
- `qwen2.5:3b-instruct` for chat and interview-detail extraction
- `nomic-embed-text` for document and question embeddings
- Qdrant for vector storage
- SQLite with SQLAlchemy for document metadata and interview bookings
- Redis for chat history and incomplete booking details
- PyPDF for PDF text extraction
- Pytest for unit tests

## Project structure

```text
rag-interview-assistant/
├── app/
│   ├── main.py
│   ├── api/
│   │   ├── ingestion.py
│   │   └── conversation.py
│   ├── core/
│   │   └── config.py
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
│   ├── database/
│   │   ├── connection.py
│   │   ├── models.py
│   │   └── repository.py
│   ├── schemas/
│   │   ├── document.py
│   │   ├── chat.py
│   │   └── booking.py
├── tests/
├── data/
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Models

The default models are selected to balance response quality and local hardware use:

| Purpose | Ollama model | Use |
|---|---|---|
| Chat and booking extraction | `qwen2.5:3b-instruct` | Answers document questions and returns structured booking details |
| Embeddings | `nomic-embed-text` | Converts document chunks and questions into vectors for retrieval |

Qwen2.5 3B Instruct is a small instruction-following model that is suitable for local RAG and structured interview-detail extraction. The Ollama model page lists this tag at about 1.9 GB. With a 4 GB GPU, keep the context length modest; Ollama can also use system RAM when the model does not fit entirely in VRAM.

## Requirements

- Python 3.10 or newer (Python 3.12 recommended)
- Docker and Docker Compose
- Ollama installed and running locally

Install Ollama on Linux using its official installation instructions, then download the models:

```bash
ollama pull qwen2.5:3b-instruct
ollama pull nomic-embed-text
```

Check that Ollama is running and the models are installed:

```bash
ollama list
curl http://localhost:11434/api/tags
```

The application connects directly to `http://localhost:11434`. It calls Ollama's `/api/chat` endpoint with `qwen2.5:3b-instruct` for answers and interview-detail extraction, and `/api/embed` with `nomic-embed-text` for document and question embeddings.

## Run locally

From the project folder:

```bash
# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate

# Install Python dependencies
pip install -r requirements.txt

# Create the local configuration file
cp .env.example .env

# Start Qdrant and Redis
docker compose up -d qdrant redis

# Start the FastAPI server
uvicorn app.main:app --reload
```

Open <http://localhost:8000/docs> to use the API documentation.

The default SQL database is SQLite at `data/app.db`. The application creates its tables when it starts.

## Configuration

The `.env.example` file contains all settings. The important local model settings are:

```env
OLLAMA_BASE_URL=http://localhost:11434
CHAT_MODEL=qwen2.5:3b-instruct
EMBEDDING_MODEL=nomic-embed-text
OLLAMA_TIMEOUT_SECONDS=180
OLLAMA_CONTEXT_LENGTH=4096
OLLAMA_KEEP_ALIVE=10m
```

No API key is needed. Change `CHAT_MODEL` or `EMBEDDING_MODEL` only after pulling the corresponding model with Ollama.

Large documents are processed incrementally. By default, the API sends 32 chunks per Ollama embedding request and writes up to 128 vectors per Qdrant upsert. These settings can be adjusted with `EMBEDDING_BATCH_SIZE` and `QDRANT_UPSERT_BATCH_SIZE` in `.env`. The API logs each embedding batch so you can follow progress in the Uvicorn terminal.

**Important:** When changing the embedding model, delete/recreate the Qdrant collection and upload the documents again. Different embedding models can produce vectors with different dimensions, and old vectors should not be mixed with new ones.

## Run with Docker Compose

The simplest setup is to run Ollama and FastAPI directly on the host, while Qdrant and Redis run in Docker:

```bash
docker compose up -d qdrant redis
uvicorn app.main:app --reload
```

The Compose file also contains an `api` container. To use that container, the host's Ollama service must be reachable from Docker at `host.docker.internal:11434`. On Linux this may require configuring Ollama to listen on the host interface and restricting access with your firewall. For a first run, running FastAPI directly on the host is simpler and keeps Ollama on its normal local address.

## API endpoints

### 1. Upload a document

`POST /api/v1/documents/upload`

This endpoint accepts multipart form data:

| Field | Description | Default |
|---|---|---|
| `file` | A PDF or TXT document | Required |
| `chunking_strategy` | `fixed_size` or `recursive` | `recursive` |
| `chunk_size` | Maximum chunk length in characters | `800` |
| `chunk_overlap` | Characters repeated from the previous chunk | `100` |

Example:

```bash
curl -X POST http://localhost:8000/api/v1/documents/upload \
  -F "file=@data/palm_mind_overview.txt" \
  -F "chunking_strategy=recursive" \
  -F "chunk_size=500" \
  -F "chunk_overlap=80"
```

`GET /api/v1/documents` lists uploaded document records.

### 2. Ask a question or book an interview

`POST /api/v1/chat`

Example request:

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"candidate-001","message":"What is this document about?"}'
```

Use the same `session_id` for follow-up messages. Redis stores recent messages for each session.

To start a booking, send a message such as:

```text
I would like to book an interview.
```

The assistant asks for any missing details: full name, email, date, and time. The local model extracts the details into a JSON structure. Python validates them before saving the booking in the SQL database. An email is accepted only when it appears in the user's message.

The requested date and time are stored as provided. This project does not check calendar availability or send calendar invitations.

## How the RAG flow works

1. The user uploads a PDF or TXT file.
2. The backend extracts its text.
3. The selected chunking strategy splits the text.
4. Ollama's embedding model converts each chunk into a vector.
5. Qdrant stores the vectors with the document ID, filename, chunk index, and text.
6. When a question arrives, the backend embeds it and searches Qdrant for relevant chunks.
7. The retrieved text and recent conversation history are sent to the local chat model.
8. The answer and source information are returned, and the conversation is saved in Redis.

The RAG pipeline is implemented directly in Python. It does not use `RetrievalQAChain`, FAISS, or Chroma.

## Run tests

Run the unit tests from the project root:

```bash
pytest -q
```

The test suite includes checks for chunking, booking field validation, conversation routing (so ordinary questions do not trigger booking-detail extraction), and upload-file cleanup on validation failures.

These are unit tests and are designed to run without starting Ollama, Qdrant, or Redis. They do not replace an end-to-end test of document ingestion, retrieval, multi-turn chat, and interview booking against the running services. Run those API checks separately using the local setup above.

**Test status:** The tests are included in the repository, but a passing test run is not claimed here. Run `pytest -q` in your environment and check the output before treating the suite as verified.

## Current limitations

- Scanned PDFs without selectable text are not processed because OCR is not included.
- Booking details are saved, but the project does not check real calendar availability or prevent duplicate time slots.
- Redis is required for chat history and incomplete booking details.
- The project is backend-only; no frontend is included.
