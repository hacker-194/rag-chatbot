import re

from app.schemas.document import ChunkingStrategy


def _fixed_size_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    step = chunk_size - overlap

    for start in range(0, len(text), step):
        chunk = text[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(text):
            break

    return chunks


def _split_recursive(text: str, limit: int, separators: list[str]) -> list[str]:
    """Split at paragraphs, lines, sentences, and finally spaces."""
    if len(text) <= limit:
        return [text.strip()] if text.strip() else []

    separator = next((item for item in separators if item in text), None)
    if separator is None:
        return [text[index : index + limit] for index in range(0, len(text), limit)]

    separator_position = separators.index(separator)
    smaller_separators = separators[separator_position + 1 :]
    parts = text.split(separator)

    chunks: list[str] = []
    current = ""

    for index, part in enumerate(parts):
        # Keep the separator so punctuation and word spacing are not lost.
        piece = part + (separator if index < len(parts) - 1 else "")
        if not piece:
            continue

        if len(piece) > limit:
            if current.strip():
                chunks.append(current)
                current = ""
            chunks.extend(_split_recursive(piece, limit, smaller_separators))
            continue

        if not current or len(current) + len(piece) <= limit:
            current += piece
        else:
            chunks.append(current)
            current = piece

    if current.strip():
        chunks.append(current)

    return chunks


def _recursive_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    # Leave room for the previous chunk's tail, which is added as overlap.
    content_limit = max(1, chunk_size - overlap - 1)
    chunks = _split_recursive(
        text,
        content_limit,
        ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "],
    )

    if overlap == 0 or len(chunks) < 2:
        return chunks

    result = [chunks[0].strip()]
    for index in range(1, len(chunks)):
        prefix = chunks[index - 1][-overlap:]
        result.append(f"{prefix}{chunks[index]}".strip())
    return result


def chunk_text(
    text: str,
    strategy: ChunkingStrategy,
    chunk_size: int = 800,
    overlap: int = 100,
) -> list[str]:
    """Split text using either fixed-size or recursive character chunking."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_overlap must be between zero and chunk_size - 1")

    clean_text = re.sub(r"[ \t]+", " ", text)
    clean_text = re.sub(r"\n[ \t]*\n+", "\n\n", clean_text).strip()
    if not clean_text:
        return []

    if strategy == ChunkingStrategy.fixed_size:
        return _fixed_size_chunks(clean_text, chunk_size, overlap)
    return _recursive_chunks(clean_text, chunk_size, overlap)
