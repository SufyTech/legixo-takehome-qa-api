"""
Deliberately simple chunker: split on paragraph breaks, then pack paragraphs
into chunks up to chunk_size characters, carrying a bit of overlap forward so
a fact that sits right at a chunk boundary doesn't get orphaned.

No external splitter library — the logic is short enough to read (and
explain in the take-home video) in under a minute.
"""
from dataclasses import dataclass

from app.config import settings


@dataclass
class Chunk:
    text: str
    chunk_index: int
    source_file: str


def chunk_text(text: str, source_file: str) -> list[Chunk]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        return []

    chunks: list[Chunk] = []
    current = ""
    for para in paragraphs:
        candidate = f"{current}\n\n{para}".strip() if current else para

        if len(candidate) <= settings.chunk_size:
            current = candidate
            continue

        # candidate is too big -> flush what we have, start a new chunk
        if current:
            chunks.append(current)

        if len(para) <= settings.chunk_size:
            current = para
        else:
            # a single paragraph bigger than chunk_size: hard-split it
            for i in range(0, len(para), settings.chunk_size - settings.chunk_overlap):
                piece = para[i : i + settings.chunk_size]
                chunks.append(piece)
            current = ""

    if current:
        chunks.append(current)

    # carry a small overlap from the tail of chunk N into the start of chunk N+1
    overlapped: list[str] = []
    for i, c in enumerate(chunks):
        if i == 0:
            overlapped.append(c)
        else:
            tail = overlapped[i - 1][-settings.chunk_overlap :]
            overlapped.append(f"{tail}\n...\n{c}" if tail else c)

    return [
        Chunk(text=text_piece, chunk_index=i, source_file=source_file)
        for i, text_piece in enumerate(overlapped)
    ]
