from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database.connection import get_db
from app.schemas.booking import BookingResponse
from app.schemas.chat import ChatRequest, ChatResponse, SourceInfo
from app.services import chat_memory, interview_booking, rag_pipeline
from app.services.llm import Message

router = APIRouter(prefix="/chat", tags=["conversation"])
DbSession = Annotated[Session, Depends(get_db)]


@router.post("", response_model=ChatResponse)
def chat(request: ChatRequest, db: DbSession) -> ChatResponse:
    history: list[Message] = chat_memory.get_history(request.session_id)
    extracted = interview_booking.extract_booking_details(history, request.message)

    if extracted.intent == "book_interview" or interview_booking.is_booking_in_progress(request.session_id):
        answer, saved_booking = interview_booking.handle_booking(
            db, request.session_id, extracted, request.message
        )
        response = ChatResponse(
            session_id=request.session_id,
            answer=answer,
            booking=BookingResponse.model_validate(saved_booking) if saved_booking else None,
        )
    else:
        answer, results = rag_pipeline.answer_question(history, request.message)
        sources = [
            SourceInfo(
                filename=result.filename,
                chunk_index=result.chunk_index,
                score=round(result.score, 3),
            )
            for result in results
        ]
        response = ChatResponse(
            session_id=request.session_id,
            answer=answer,
            sources=sources,
        )

    chat_memory.save_turn(request.session_id, request.message, response.answer)
    return response
