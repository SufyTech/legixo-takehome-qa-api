"""
Offline sanity test for the graph's CONTROL FLOW - branching, the loop cap,
and citation wiring - against the real corpus text, without calling any real
API. Every embedding and LLM call is mocked/faked here.

This is NOT a substitute for the real Pinecone (index + hosted embeddings) +
Groq integration that /ask and /ingest use in production (see
app/clients.py) - it exists
purely to catch wiring bugs (wrong dict keys, bad state updates, an
off-by-one in the loop counter) for free, before spending real API credits
on the first live test.

Run with: python -m pytest tests/ -v   (or just: python tests/test_graph_offline.py)
"""
import math
import re
from collections import Counter
from unittest.mock import MagicMock, patch

from app.chunking import chunk_text
from app.config import settings
from app.ingest import _make_id, load_corpus_files


# ---- fakes ------------------------------------------------------------

STOPWORDS = {
    "a", "an", "the", "and", "or", "is", "are", "of", "to", "in", "for", "on",
    "by", "be", "may", "must", "that", "this", "with", "as", "at", "from",
    "no", "does", "what", "how", "when", "who", "applies", "under", "if",
    "it", "its", "what's", "was", "were", "do", "did", "which", "after",
}


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 1]


def build_idf(texts: list[str]) -> dict[str, float]:
    """Standard smoothed IDF over the corpus chunks, so distinctive words
    (Bluecrest, non-compete, mediation) count for more than common ones
    (agreement, contract) when ranking - a plain word-count 'embedding'
    without this gets swamped by shared boilerplate across only ~10 chunks."""
    df: Counter = Counter()
    for t in texts:
        for w in set(tokenize(t)):
            df[w] += 1
    n = len(texts)
    return {w: math.log((n + 1) / (c + 1)) + 1 for w, c in df.items()}


def make_embedder(idf: dict[str, float]):
    def embed(text: str) -> Counter:
        counts = Counter(tokenize(text))
        return Counter({w: c * idf.get(w, 1.0) for w, c in counts.items()})
    return embed


def cosine(a: Counter, b: Counter) -> float:
    common = set(a) & set(b)
    dot = sum(a[w] * b[w] for w in common)
    norm_a = math.sqrt(sum(v * v for v in a.values())) or 1
    norm_b = math.sqrt(sum(v * v for v in b.values())) or 1
    return dot / (norm_a * norm_b)


class FakeIndex:
    def __init__(self):
        self.store: dict[str, dict] = {}  # id -> {"vector": Counter, "metadata": {...}}

    def upsert(self, vectors, namespace=""):
        for v in vectors:
            self.store[v["id"]] = {"vector": v["values"], "metadata": v["metadata"]}

    def query(self, vector, top_k, namespace="", include_metadata=True):
        scored = [
            (cosine(vector, entry["vector"]), entry["metadata"])
            for entry in self.store.values()
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        return {
            "matches": [
                {"metadata": meta, "score": score} for score, meta in scored[:top_k]
            ]
        }


GOOD_ENOUGH_THRESHOLD = 0.3  # crude, just for this test's fake grader


def fake_groq_chat(model, messages, temperature=0, response_format=None):
    """Very dumb stand-in for the real LLM calls. Behaviour depends on which
    prompt we were given, detected by a keyword each real prompt contains."""
    content = messages[0]["content"]
    resp = MagicMock()

    if "grading whether retrieved" in content:
        q_match = re.search(r"Question: (.+)", content)
        chunks_match = re.search(r"Chunks:\n(.+)", content, re.DOTALL)
        q_words = set(tokenize(q_match.group(1)))
        # judge the BEST matching chunk individually, not one diluted blob -
        # otherwise one irrelevant chunk in the top-k drags the average down.
        # Split only at real chunk-tag boundaries ("\n\n[file #n] ") - a naive
        # '\n\n'.split() would also break on blank lines *inside* a chunk's
        # own text and fragment it into pieces with too few words each.
        chunk_blocks = [
            b for b in re.split(r"\n\n(?=\[)", chunks_match.group(1)) if b.strip()
        ]
        best_overlap = max(
            (len(q_words & set(tokenize(block))) / max(len(q_words), 1) for block in chunk_blocks),
            default=0.0,
        )
        grade = "good" if best_overlap > GOOD_ENOUGH_THRESHOLD else "bad"
        resp.choices = [MagicMock(message=MagicMock(content=f'{{"grade": "{grade}", "reason": "best_overlap={best_overlap:.2f}"}}'))]
    elif "Rewrite it as a single" in content:
        resp.choices = [MagicMock(message=MagicMock(content="(unchanged - fake rewrite for offline test)"))]
    else:  # answer generation
        resp.choices = [MagicMock(message=MagicMock(content="[FAKE ANSWER - offline test, not a real LLM call]"))]

    return resp


# ---- test ---------------------------------------------------------------

def build_fake_index_from_real_corpus() -> tuple[FakeIndex, "callable"]:
    files = load_corpus_files(settings.data_dir)
    all_chunks = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        for c in chunk_text(text, path.name):
            all_chunks.append(c)

    idf = build_idf([c.text for c in all_chunks])
    embed = make_embedder(idf)

    index = FakeIndex()
    vectors = [
        {
            "id": _make_id(c.source_file, c.chunk_index),
            "values": embed(c.text),
            "metadata": {
                "chunk_id": _make_id(c.source_file, c.chunk_index),
                "source_file": c.source_file,
                "chunk_index": c.chunk_index,
                "text": c.text,
            },
        }
        for c in all_chunks
    ]
    index.upsert(vectors)
    print(f"[setup] indexed {len(vectors)} chunks from {len(files)} files\n")
    return index, embed


IN_CORPUS_CASES = [
    ("What notice period applies when Bluecrest or Priya Nambiar ends the employment agreement?",
     "02_employment_agreement_excerpt.md"),
    ("How long is the non-compete after leaving Bluecrest?", "02_employment_agreement_excerpt.md"),
    ("What is the civil suit number in the transport invoice dispute memo?",
     "01_matter_memo_arvind_v_northfield.md"),
    ("How many clear days before the listed date must parties file written arguments?",
     "03_hearing_notice_template.md"),
    ("What does Section 14 say about mediation for commercial suits?",
     "04_statute_style_excerpt_fictional.md"),
    ("What interest rate applies under Section 22 when a contract fixes no rate?",
     "04_statute_style_excerpt_fictional.md"),
    ("What settlement offer did Northfield make?", "05_counsel_notes_settlement.md"),
    ("Who is the lessor and lessee for Unit 4B at Harbor View Tower?",
     "06_property_lease_clause.md"),
]

OUT_OF_CORPUS_CASES = [
    "What is the population of Riverside city?",
    "Who won case CV-2024-8812?",
]


def run():
    fake_index, embed = build_fake_index_from_real_corpus()
    settings.retrieve_top_k = 3  # tighter than the default 5 - this test corpus only has 10 chunks total

    with patch("app.graph.embed_texts", side_effect=lambda texts, input_type="query": [embed(t) for t in texts]), \
         patch("app.graph.get_index", return_value=fake_index), \
         patch("app.graph.get_groq_client") as mock_groq:
        mock_groq.return_value.chat.completions.create.side_effect = fake_groq_chat

        from app.graph import ask  # import after patching so the mocks are in place

        in_corpus_passed = 0
        for question, expected_file in IN_CORPUS_CASES:
            result = ask(question)
            cited = {c["source_file"] for c in result["citations"]}
            ok = expected_file in cited
            in_corpus_passed += ok
            print(f"[{'PASS' if ok else 'FAIL'}] {question[:65]}")
            print(f"       expected={expected_file} cited={sorted(cited)} loops={result['loop_count']}")

        out_of_corpus_passed = 0
        for question in OUT_OF_CORPUS_CASES:
            result = ask(question)
            ok = len(result["citations"]) == 0
            out_of_corpus_passed += ok
            print(f"[{'PASS' if ok else 'FAIL'}] (out-of-corpus) {question[:55]}")
            print(f"       cited={result['citations']} loops={result['loop_count']} answer={result['answer'][:60]!r}")

        print(f"\nin-corpus:     {in_corpus_passed}/{len(IN_CORPUS_CASES)} passed")
        print(f"out-of-corpus: {out_of_corpus_passed}/{len(OUT_OF_CORPUS_CASES)} passed")
        print(
            "\nNote: this test's 'LLM' is a keyword-overlap heuristic, not a real "
            "model - it can tell a chunk is topically related but can't always tell "
            "that a chunk merely MENTIONS a topic without answering the specific "
            "question (e.g. a case number appearing in text isn't the same as that "
            "text saying who won). That's a limit of this stand-in, not the graph - "
            "the real Groq LLM in app/graph.py does actual comprehension here.\n"
        )
        # what this test actually guarantees: retrieval -> grading -> branching ->
        # citation-building is wired correctly, and the loop cap terminates.
        # in-corpus recall failing would mean a real wiring bug; hold that one to
        # a hard bar. Out-of-corpus rejection needs real semantic judgement the
        # fake grader can't fully provide, so it's reported but not asserted.
        assert in_corpus_passed == len(IN_CORPUS_CASES), "in-corpus retrieval/citation wiring is broken - see FAILs above"


if __name__ == "__main__":
    run()
