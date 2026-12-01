import io
import re
from pathlib import Path

from pypdf import PdfReader


def extract_text(filename: str, file_content: bytes) -> str:
    """Extract text from a PDF or a plain text file."""
    extension = Path(filename).suffix.lower()

    if extension == ".txt":
        text = file_content.decode("utf-8", errors="replace")
    elif extension == ".pdf":
        try:
            pdf = PdfReader(io.BytesIO(file_content))
            text = "\n".join(page.extract_text() or "" for page in pdf.pages)
        except Exception as exc:
            raise ValueError("Could not read this PDF file") from exc
    else:
        raise ValueError("Only PDF and TXT files are supported")

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
    if not text:
        raise ValueError("The file does not contain readable text")

    return text
