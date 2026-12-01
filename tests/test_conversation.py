from app.api.conversation import _is_booking_request, chat
from app.schemas.booking import BookingExtraction
from app.schemas.chat import ChatRequest
from app.services import chat_memory, interview_booking, rag_pipeline


def test_regular_question_does_not_call_booking_extractor(monkeypatch) -> None:
    monkeypatch.setattr(chat_memory, "get_history", lambda session_id: [])
    monkeypatch.setattr(chat_memory, "save_turn", lambda *args: None)
    monkeypatch.setattr(interview_booking, "is_booking_in_progress", lambda session_id: False)
    monkeypatch.setattr(
        interview_booking,
        "extract_booking_details",
        lambda *args: (_ for _ in ()).throw(AssertionError("unexpected LLM call")),
    )
    monkeypatch.setattr(rag_pipeline, "answer_question", lambda history, question: ("A document answer", []))

    response = chat(ChatRequest(session_id="test-1", message="What is the document about?"), None)

    assert response.answer == "A document answer"
    assert response.sources == []


def test_booking_request_uses_booking_extractor(monkeypatch) -> None:
    monkeypatch.setattr(chat_memory, "get_history", lambda session_id: [])
    monkeypatch.setattr(chat_memory, "save_turn", lambda *args: None)
    monkeypatch.setattr(interview_booking, "is_booking_in_progress", lambda session_id: False)
    monkeypatch.setattr(
        interview_booking,
        "extract_booking_details",
        lambda *args: BookingExtraction(intent="book_interview"),
    )
    monkeypatch.setattr(
        interview_booking,
        "handle_booking",
        lambda *args: ("Please provide your name.", None),
    )

    response = chat(ChatRequest(session_id="test-2", message="I want to book an interview"), None)

    assert response.answer == "Please provide your name."


def test_booking_detection_avoids_matching_words_inside_other_words() -> None:
    assert not _is_booking_request("Can you explain Facebook to me?")
    assert _is_booking_request("I want to schedule an interview")
