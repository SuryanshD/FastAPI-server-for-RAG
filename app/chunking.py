"""Split long text into overlapping chunks for embedding."""

import re


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    """Split `text` into chunks of at most `chunk_size` characters.

    Whitespace is normalised first. Each chunk ends on a word boundary where
    possible, and consecutive chunks share about `overlap` characters, so a
    sentence cut at a boundary still appears whole in one of them.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            # Back off to the last space so words aren't split.
            space = text.rfind(" ", start + 1, end)
            if space > start:
                end = space
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        # Step forward, keeping `overlap` characters, and start on a word.
        next_start = max(end - overlap, start + 1)
        space = text.find(" ", next_start, end)
        start = space + 1 if space != -1 else next_start
    return chunks
