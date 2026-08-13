"""
FastAPI app.

    POST /ask      - {"question": "..."} -> answer + citations + trace
    POST /ingest    - loads DATA_DIR into Pinecone (idempotent - safe to re-run)
    GET  /health    - liveness check

Run with: uvicorn app.main:app --reload
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.graph import ask as run_ask
from app.ingest import ingest as run_ingest

app = FastAPI(title="Legixo Take-Home: Document Q&A API")


class AskRequest(BaseModel):
    question: str


class CitationOut(BaseModel):
    chunk_id: str
    source_file: str
    chunk_index: int


class AskResponse(BaseModel):
    answer: str
    citations: list[CitationOut]
    trace: list[str]


class IngestResponse(BaseModel):
    files_processed: int
    chunks_upserted: int
    files: list[str]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(body: AskRequest):
    if not body.question or not body.question.strip():
        raise HTTPException(status_code=400, detail="question must not be empty")
    try:
        result = run_ask(body.question)
    except Exception as exc:  # surface a clean 500 instead of a stack trace to the caller
        raise HTTPException(status_code=500, detail=f"ask failed: {exc}") from exc
    return AskResponse(answer=result["answer"], citations=result["citations"], trace=result["trace"])


@app.post("/ingest", response_model=IngestResponse)
def ingest_endpoint():
    try:
        result = run_ingest()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"ingest failed: {exc}") from exc
    return IngestResponse(**result)
