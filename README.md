# Legixo Take-Home: Document Q&A API

A small HTTP API that answers questions about a document set, grounded only
in that document set, with citations back to the exact chunk each fact came
from. Built with Python, LangGraph, and Pinecone.

## Stack

- **Python 3.10+** / **FastAPI** for the HTTP API
- **LangGraph** (`StateGraph`) for the ask flow — retrieve → grade → branch → answer/rewrite/give-up
- **Pinecone** (serverless, real API) for the vector index
- **Pinecone Inference** (`llama-text-embed-v2`, hosted) for embeddings — no OpenAI account needed
- **Groq** (`llama-3.3-70b-versatile`) for grading, query rewriting, and answer generation

See [`docs/langgraph.md`](docs/langgraph.md) for the full node map and diagram.

## 1. Install

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Set env vars

```bash
cp .env.example .env
```

Fill in `.env` with your own keys — see [`.env.example`](.env.example) for
every variable. You need:

- `PINECONE_API_KEY` — from your Pinecone project (also covers embeddings —
  see below, no separate embedding-provider key needed)
- `GROQ_API_KEY` — for the LLM steps

You do **not** need to create the Pinecone index by hand: `ensure_index_exists()`
(in `app/clients.py`) creates it on first ingest/startup if it doesn't
already exist, as a **serverless** index (`PINECONE_CLOUD` / `PINECONE_REGION`
in `.env`, default `aws` / `us-east-1`) with dimension `EMBEDDING_DIMENSION`
(1024, matching `llama-text-embed-v2`) and cosine similarity.

Embeddings are generated with Pinecone's own hosted `llama-text-embed-v2`
model via `pc.inference.embed(...)` (see `app/clients.py`), not OpenAI — so
`PINECONE_API_KEY` is the only key that touches the embedding path. This is
free on Pinecone's Starter plan (5M tokens/month as of Oct 2025 pricing),
which comfortably covers this corpus and eval set.

## 3. Get the corpus

Download `gen_ai_takehome_sample_corpus.zip` from the assignment page and
unzip its contents into `data/` — see [`data/README.md`](data/README.md) for
the exact layout expected.

## 4. Ingest

Two ways to do this — pick whichever's convenient:

```bash
# as a one-off command
python -m app.ingest

# or, once the server is running, as an API call
curl -X POST http://localhost:8000/ingest
```

Both call the same `ingest()` function in `app/ingest.py`.

**Re-running ingest is safe.** Each chunk's vector ID is a deterministic
`sha1(source_file + "::" + chunk_index)`, so ingesting the same files again
just overwrites the same Pinecone points — no duplicates, no need to clear
the namespace first. Only re-ingest a *changed* corpus if you've renamed
files (a rename changes the ID, so the old points would need a manual
`delete`).

## 5. Run the API

```bash
uvicorn app.main:app --reload
```

Server comes up at `http://localhost:8000` (interactive docs at `/docs`).

## 6. Ask it something

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What notice period applies when Bluecrest or Priya Nambiar ends the employment agreement?"}'
```

Response shape:

```json
{
  "answer": "...",
  "citations": [
    {"chunk_id": "...", "source_file": "02_employment_agreement_excerpt.md", "chunk_index": 0}
  ],
  "trace": [
    "retrieve: searched for '...', got 5 chunks",
    "grade_chunks: good (...)",
    "generate_answer: wrote answer grounded in retrieved chunks"
  ]
}
```

`trace` is the optional step-by-step log the brief mentions — useful for
showing the branch/loop behavior in the demo video without digging into logs.

Try an out-of-corpus question too, e.g. *"What is the population of Riverside
city?"* — it should come back with no citations and an honest "can't find
this" answer instead of a guess.

## Offline control-flow check (no API keys needed)

```bash
PYTHONPATH=. python tests/test_graph_offline.py
```

Mocks the embedding call, Pinecone, and the LLM with a crude keyword-overlap
stand-in, then runs the real graph against the real corpus text. This
**never replaces** the required real Pinecone (index + hosted embeddings) and
Groq integration — it
exists purely to catch wiring bugs (bad state updates, a broken loop
counter, malformed citations) for free, before spending real API credits on
the first live test. All 8 in-corpus questions route to the correct source
file; out-of-corpus rejection needs real semantic judgement the fake grader
can't fully replicate, so those two are reported but not asserted (see the
note the script prints).

## Self-test

```bash
python -m eval.run_eval
```

Runs every question in [`eval/test_cases.json`](eval/test_cases.json)
against the running API, checks citations against expected source files
(and checks out-of-corpus questions return *no* citations), and writes
pass/fail notes back into that file.

## What's included / what I skipped

- Included: ingest with idempotent upserts, the full retrieve → grade →
  branch → answer/rewrite/give-up graph with a hard loop cap, `/ask` +
  `/ingest` + `/health` endpoints, the required self-test script, an extra
  offline (no-API-key) control-flow test, this README, LangGraph docs.
- Skipped (not required, listed as optional extras in the brief): LangSmith
  tracing, hybrid search, a reranker. `trace` in the `/ask` response covers
  the same debugging need at a smaller scope.

## Demo video

[Watch the demo](https://www.youtube.com/watch?v=mdTscHY13ks) — install,
ingest, start API, call /ask, a couple of good answers with citations, one
out-of-corpus question, walkthrough of the LangGraph layout, and a live run
of the eval suite (15/15 passing).
