from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models import Booking, Document


def add_document(db: Session, document: Document) -> Document:
    db.add(document)
    db.flush()  # Assign an ID before saving its chunks in Qdrant.
    return document


def list_documents(db: Session) -> list[Document]:
    query = select(Document).order_by(Document.id.desc())
    return list(db.scalars(query))


def add_booking(db: Session, booking: Booking) -> Booking:
    db.add(booking)
    db.commit()
    db.refresh(booking)
    return booking
