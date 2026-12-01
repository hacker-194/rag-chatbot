import datetime as dt
import json

from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.database.models import Booking
from app.database.repository import add_booking
from app.schemas.booking import BookingDetails, BookingExtraction
from app.services import chat_memory
from app.services.llm import Message, get_chat_response

FIELDS = ("name", "email", "date", "time")
FIELD_LABELS = {
    "name": "your full name",
    "email": "your email address",
    "date": "the interview date (YYYY-MM-DD)",
    "time": "the interview time (for example, 14:30)",
}


def extract_booking_details(
    history: list[Message], message: str
) -> BookingExtraction:
    today = dt.date.today().isoformat()
    prompt = f"""Today's date is {today}.
You are checking whether the user wants to book an interview.
Return a JSON object with these fields: intent, name, email, date, time.
Set intent to "book_interview" when the user asks to book an interview or gives details
for a booking already being discussed. Otherwise use "question".
Only extract details the user actually provided. Use null for missing details.
Convert dates to YYYY-MM-DD and times to 24-hour HH:MM. Never guess an email address.
Return JSON only.
"""
    messages: list[Message] = [
        {"role": "system", "content": prompt},
        *history,
        {"role": "user", "content": message},
    ]

    try:
        result = json.loads(
            get_chat_response(
                messages,
                json_mode=True,
                json_schema=BookingExtraction.model_json_schema(),
            )
        )
        return BookingExtraction.model_validate(result)
    except (json.JSONDecodeError, ValidationError, TypeError):
        return BookingExtraction()


def handle_booking(
    db: Session,
    session_id: str,
    extracted: BookingExtraction,
    message: str,
) -> tuple[str, Booking | None]:
    draft = chat_memory.get_booking_draft(session_id)

    for field in FIELDS:
        value = getattr(extracted, field)
        if not value:
            continue

        value = str(value).strip()
        # Only accept an email if it appears in the user's own message.
        if field == "email" and value.lower() not in message.lower():
            continue
        draft[field] = value

    try:
        details = BookingDetails.model_validate(draft)
    except ValidationError as error:
        # Keep valid details and ask the user only for missing or invalid ones.
        invalid_fields: set[str] = set()
        for item in error.errors():
            if item["type"] != "missing":
                invalid_fields.add(str(item["loc"][0]))

        for field in invalid_fields:
            draft.pop(field, None)

        chat_memory.save_booking_draft(session_id, draft)
        missing = [FIELD_LABELS[field] for field in FIELDS if field not in draft]
        return "Sure, I can help book the interview. Please provide " + ", ".join(missing) + ".", None

    booking = Booking(
        session_id=session_id,
        name=details.name,
        email=str(details.email),
        interview_date=details.date,
        interview_time=details.time,
    )
    saved_booking = add_booking(db, booking)
    chat_memory.clear_booking_draft(session_id)

    answer = (
        f"Your interview details have been saved for {details.date:%A, %d %B %Y} "
        f"at {details.time:%H:%M}. Your booking ID is {saved_booking.id}."
    )
    return answer, saved_booking


def is_booking_in_progress(session_id: str) -> bool:
    return bool(chat_memory.get_booking_draft(session_id))
