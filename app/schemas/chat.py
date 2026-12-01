from pydantic import BaseModel, Field

from app.schemas.booking import BookingResponse


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=2000)


class SourceInfo(BaseModel):
    filename: str
    chunk_index: int
    score: float


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    sources: list[SourceInfo] = Field(default_factory=list)
    booking: BookingResponse | None = None
