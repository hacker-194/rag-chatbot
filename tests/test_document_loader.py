import pytest

from app.services.document_loader import extract_text


def test_extract_text_from_txt_file() -> None:
    content = b"First line.\n\nSecond   line."
    assert extract_text("notes.txt", content) == "First line.\n\nSecond line."


def test_extract_text_rejects_unsupported_file_type() -> None:
    with pytest.raises(ValueError, match="Only PDF and TXT"):
        extract_text("notes.docx", b"content")


def test_extract_text_rejects_empty_document() -> None:
    with pytest.raises(ValueError, match="does not contain readable text"):
        extract_text("empty.txt", b"  \n  ")
