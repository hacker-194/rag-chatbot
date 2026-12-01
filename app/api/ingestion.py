import logging
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.connection import get_db
from app.database.models import Document
from app.database.repository import add_document, list_documents
from app.schemas.document import ChunkingStrategy, DocumentResponse
from app.services.chunking import chunk_text
from app.services.document_loader import extract_text
from app.services.embedding import embed_chunk_batches
from app.services.vector_store import delete_document_chunks, save_chunks

router = APIRouter(prefix="/documents", tags=["documents"])
logger = logging.getLogger(__name__)
DbSession = Annotated[Session, Depends(get_db)]


@router.post("/upload", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
def upload_document(
    db: DbSession,
    file: Annotated[UploadFile, File()],
    chunking_strategy: Annotated[ChunkingStrategy, Form()] = ChunkingStrategy.recursive,
    chunk_size: Annotated[int, Form(ge=100, le=4000)] = 800,
    chunk_overlap: Annotated[int, Form(ge=0, le=3999)] = 100,
) -> Document:
    filename = file.filename or "uploaded-file"
    document: Document | None = None

    try:
        content = file.file.read(settings.max_upload_size + 1)
        if len(content) > settings.max_upload_size:
            raise HTTPException(status_code=413, detail="File is larger than 10 MB")

        try:
            text = extract_text(filename, content)
            chunks = chunk_text(text, chunking_strategy, chunk_size, chunk_overlap)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if not chunks:
            raise HTTPException(status_code=400, detail="The document does not contain extractable text")

        document = Document(
            filename=filename,
            file_type=filename.rsplit(".", 1)[-1].lower(),
            chunk_strategy=chunking_strategy.value,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            chunk_count=len(chunks),
        )

        try:
            add_document(db, document)

            # Process vectors in batches to keep memory use predictable.
            pending_chunks: list[str] = []
            pending_vectors: list[list[float]] = []
            saved_count = 0
            for _start_index, chunk_batch, vector_batch in embed_chunk_batches(chunks):
                pending_chunks.extend(chunk_batch)
                pending_vectors.extend(vector_batch)

                if len(pending_chunks) >= settings.qdrant_upsert_batch_size:
                    save_chunks(
                        document.id, filename, pending_chunks, pending_vectors,
                        start_index=saved_count,
                    )
                    saved_count += len(pending_chunks)
                    logger.info("Stored %s/%s vectors for %s", saved_count, len(chunks), filename)
                    pending_chunks.clear()
                    pending_vectors.clear()

            if pending_chunks:
                save_chunks(
                    document.id, filename, pending_chunks, pending_vectors,
                    start_index=saved_count,
                )
                saved_count += len(pending_chunks)
                logger.info("Stored %s/%s vectors for %s", saved_count, len(chunks), filename)

            db.commit()
            db.refresh(document)
        except Exception:
            db.rollback()
            if document.id is not None:
                try:
                    delete_document_chunks(document.id)
                except Exception:
                    logger.exception("Could not remove partial Qdrant vectors for document %s", document.id)
            raise

        return document
    finally:
        file.file.close()


@router.get("", response_model=list[DocumentResponse])
def get_documents(db: DbSession) -> list[Document]:
    return list_documents(db)
