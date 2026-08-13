"""
Ingestion: read every .md/.txt file under DATA_DIR, chunk it, embed the
chunks, and upsert them into Pinecone with metadata (chunk id, source file,
chunk index, and the chunk text itself so we can build citations later
without a second lookup).

Vector IDs are deterministic (sha1 of "source_file::chunk_index"), so running
ingest twice on the same files just overwrites the same points instead of
creating duplicates. See README's Pinecone checklist section.
"""
import hashlib
from pathlib import Path

from app.chunking import chunk_text
from app.clients import embed_texts, ensure_index_exists, get_index
from app.config import settings

SUPPORTED_EXTENSIONS = {".md", ".txt"}
# Corpus zips/repos commonly ship a README describing the files, not a
# document to answer questions from - skip it so it never shows up as a
# citation source.
EXCLUDED_STEMS = {"readme"}


def _make_id(source_file: str, chunk_index: int) -> str:
    raw = f"{source_file}::{chunk_index}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def load_corpus_files(data_dir: str) -> list[Path]:
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(
            f"Data dir '{data_dir}' does not exist. Drop the corpus files there first."
        )
    return sorted(
        p
        for p in root.rglob("*")
        if p.suffix.lower() in SUPPORTED_EXTENSIONS and p.stem.lower() not in EXCLUDED_STEMS
    )


def ingest(data_dir: str | None = None, batch_size: int = 100) -> dict:
    data_dir = data_dir or settings.data_dir
    files = load_corpus_files(data_dir)
    if not files:
        return {"files_processed": 0, "chunks_upserted": 0, "files": []}

    ensure_index_exists()
    index = get_index()

    all_chunks = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        # store source as a relative path so citations are stable regardless
        # of where the repo is checked out
        source_file = str(path.relative_to(data_dir))
        all_chunks.extend(chunk_text(text, source_file))

    total_upserted = 0
    for i in range(0, len(all_chunks), batch_size):
        batch = all_chunks[i : i + batch_size]
        vectors = embed_texts([c.text for c in batch], input_type="passage")
        payload = [
            {
                "id": _make_id(c.source_file, c.chunk_index),
                "values": vec,
                "metadata": {
                    "chunk_id": _make_id(c.source_file, c.chunk_index),
                    "source_file": c.source_file,
                    "chunk_index": c.chunk_index,
                    "text": c.text,
                },
            }
            for c, vec in zip(batch, vectors)
        ]
        index.upsert(vectors=payload, namespace=settings.pinecone_namespace)
        total_upserted += len(payload)

    return {
        "files_processed": len(files),
        "chunks_upserted": total_upserted,
        "files": [str(p.relative_to(data_dir)) for p in files],
    }


if __name__ == "__main__":
    result = ingest()
    print(f"Processed {result['files_processed']} files, upserted {result['chunks_upserted']} chunks.")
    for f in result["files"]:
        print(f"  - {f}")
