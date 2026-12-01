from io import BytesIO

import pytest
from fastapi import HTTPException, UploadFile

from app.api.ingestion import upload_document
from app.core.config import settings


def test_upload_file_is_closed_when_file_type_is_rejected() -> None:
    upload = UploadFile(filename="notes.doc", file=BytesIO(b"not supported"))

    with pytest.raises(HTTPException) as error:
        upload_document(None, upload)

    assert error.value.status_code == 400
    assert upload.file.closed


def test_upload_file_is_closed_when_file_is_too_large(monkeypatch) -> None:
    monkeypatch.setattr(settings, "max_upload_size", 3)
    upload = UploadFile(filename="notes.txt", file=BytesIO(b"four"))

    with pytest.raises(HTTPException) as error:
        upload_document(None, upload)

    assert error.value.status_code == 413
    assert upload.file.closed
