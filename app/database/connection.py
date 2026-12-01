from collections.abc import Iterator
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings


# Make sure the default SQLite folder exists before opening the database.
if settings.database_url.startswith("sqlite:///"):
    database_file = settings.database_url.replace("sqlite:///", "", 1)
    if database_file != ":memory:":
        Path(database_file).parent.mkdir(parents=True, exist_ok=True)

sqlite_options = (
    {"check_same_thread": False}
    if settings.database_url.startswith("sqlite")
    else {}
)

engine = create_engine(
    settings.database_url,
    connect_args=sqlite_options,
    pool_pre_ping=True,
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def get_db() -> Iterator[Session]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
