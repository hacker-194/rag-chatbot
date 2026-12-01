from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api import conversation, ingestion
from app.core.config import settings
from app.database import models  # noqa: F401 - registers database tables
from app.database.connection import Base, engine
from app.services.llm import OllamaError


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(title=settings.app_name, lifespan=lifespan)
app.include_router(ingestion.router, prefix="/api/v1")
app.include_router(conversation.router, prefix="/api/v1")


@app.get("/health", tags=["health"])
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.exception_handler(OllamaError)
def handle_ollama_error(request: Request, exc: OllamaError) -> JSONResponse:
    return JSONResponse(
        status_code=502,
        content={"detail": str(exc)},
    )
