"""Split documents into overlapping chunks, keeping provenance.

Every chunk remembers which file it came from and its 1-based number
within that file, so answers can cite it like:
    [source: warranty-policy.md, chunk 2]
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str  # filename only, e.g. "services-and-prices.md"
    chunk_number: int  # 1-based, per source file

    @property
    def citation(self) -> str:
        return f"[source: {self.source}, chunk {self.chunk_number}]"


def chunk_text(text, source, chunk_size=500, overlap=80):
    """Split `text` into chunks of at most `chunk_size` characters.

    Consecutive chunks overlap by `overlap` characters so a fact that
    straddles a boundary is not lost. Chunk edges fall on a nearby
    space/newline when possible, so chunks do not cut words in half.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            # Prefer breaking at the last whitespace in the second half
            # of the window, instead of mid-word.
            break_at = max(text.rfind(" ", start, end), text.rfind("\n", start, end))
            if break_at > start + chunk_size // 2:
                end = break_at

        piece = text[start:end].strip()
        if piece:
            chunks.append(Chunk(piece, source, len(chunks) + 1))

        if end >= len(text):
            break
        next_start = end - overlap
        if next_start <= start:  # guarantee progress on odd inputs
            next_start = end
        else:
            # Align the overlap start to a word boundary so chunks do
            # not begin mid-word.
            while next_start < end and not text[next_start - 1].isspace():
                next_start += 1
        start = next_start
    return chunks


def chunk_documents(documents, chunk_size=500, overlap=80):
    """Chunk every loaded document. `documents` comes from loader.py."""
    chunks = []
    for doc in documents:
        chunks.extend(chunk_text(doc.text, doc.source, chunk_size, overlap))
    return chunks
