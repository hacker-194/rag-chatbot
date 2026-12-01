import datetime as dt

import pytest
from pydantic import ValidationError

from app.schemas.booking import BookingDetails


def test_valid_booking_details() -> None:
    details = BookingDetails(
        name="Anjal Luitel",
        email="anjal@example.com",
        date="2099-01-05",
        time="14:30",
    )
    assert details.date == dt.date(2099, 1, 5)
    assert details.time == dt.time(14, 30)


def test_booking_date_cannot_be_in_the_past() -> None:
    with pytest.raises(ValidationError):
        BookingDetails(
            name="Anjal Luitel",
            email="anjal@example.com",
            date="2020-01-01",
            time="10:00",
        )


def test_email_must_be_valid() -> None:
    with pytest.raises(ValidationError):
        BookingDetails(
            name="Anjal Luitel",
            email="not-an-email",
            date="2099-01-05",
            time="10:00",
        )
