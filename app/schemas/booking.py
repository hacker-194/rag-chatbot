import datetime as dt
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


class BookingExtraction(BaseModel):
    intent: Literal["question", "book_interview"] = "question"
    name: str | None = None
    email: str | None = None
    date: str | None = None
    time: str | None = None


class BookingDetails(BaseModel):
    name: str = Field(min_length=2, max_length=150)
    email: EmailStr
    date: dt.date
    time: dt.time

    @field_validator("date")
    @classmethod
    def date_must_not_be_in_the_past(cls, value: dt.date) -> dt.date:
        if value < dt.date.today():
            raise ValueError("Interview date cannot be in the past")
        return value


class BookingResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    email: str
    interview_date: dt.date
    interview_time: dt.time
