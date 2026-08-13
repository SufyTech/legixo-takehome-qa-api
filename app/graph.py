"""
The LangGraph flow for /ask.

    START -> retrieve -> grade_chunks --(good)--> generate_answer -> END
                              |
                              +--(bad, loops left)--> rewrite_query -> retrieve (loop back)
                              |
                              +--(bad, loops used up)--> no_answer -> END

- `retrieve`       embeds the current question and searches Pinecone.
- `grade_chunks`   asks the LLM "do these chunks actually answer this
                    question?" and returns good/bad. This is the required
                    branch point.
- `rewrite_query`  only reachable while loop_count < MAX_RETRIEVE_LOOPS.
                    Asks the LLM to rephrase the question for better recall,
                    then loops back to `retrieve`.
- `generate_answer` writes the final answer, grounded only in the retrieved
                    chunks, with citations.
- `no_answer`       returned once loops run out or grading still says "bad" -
                    an honest "not in the docs" response instead of a guess.

MAX_RETRIEVE_LOOPS caps total retrieve attempts per question so a stubborn
query can't spin forever - that's the "max step / max loop" requirement.
"""
import json
import re
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from app.clients import embed_texts, get_groq_client, get_index
from app.config import settings


class Citation(TypedDict):
    chunk_id: str
    source_file: str
    chunk_index: int


class RetrievedChunk(TypedDict):
    chunk_id: str
    source_file: str
    chunk_index: int
    text: str
    score: float


class AskState(TypedDict):
    question: str
    search_query: str          # what we actually searched with (may be rewritten)
    chunks: list[RetrievedChunk]
    grade: str                 # "good" | "bad"
    grade_reason: str
    loop_count: int
    answer: str
    citations: list[Citation]
    trace: list[str]           # human-readable log of what the graph did, for the API response


def _log(state: AskState, msg: str) -> list[str]:
    return state["trace"] + [msg]


# ---- nodes ----------------------------------------------------------------


def retrieve(state: AskState) -> AskState:
    query = state.get("search_query") or state["question"]
    [vector] = embed_texts([query], input_type="query")
    index = get_index()
    result = index.query(
        vector=vector,
        top_k=settings.retrieve_top_k,
        namespace=settings.pinecone_namespace,
        include_metadata=True,
    )
    chunks: list[RetrievedChunk] = [
        {
            "chunk_id": match["metadata"]["chunk_id"],
            "source_file": match["metadata"]["source_file"],
            "chunk_index": match["metadata"]["chunk_index"],
            "text": match["metadata"]["text"],
            "score": match["score"],
        }
        for match in result["matches"]
    ]
    return {
        **state,
        "chunks": chunks,
        "loop_count": state["loop_count"] + 1,
        "trace": _log(state, f"retrieve: searched for '{query}', got {len(chunks)} chunks"),
    }


_GRADE_PROMPT = """You are grading whether retrieved document chunks are good \
enough to answer a user's question. Be strict: only say "good" if the \
chunks contain the SPECIFIC fact the question asks for (the exact number, \
    name, date, or amount) - not just the same general topic. If the chunks \
    discuss a related subject but don't state the specific fact asked, say "bad". \
    If the chunks are off topic, empty, or only tangentially related, say "bad".

Question: {question}

Chunks:
{chunks}

Respond with ONLY a JSON object: {{"grade": "good" or "bad", "reason": "one short sentence"}}"""


def grade_chunks(state: AskState) -> AskState:
    if not state["chunks"]:
        return {
            **state,
            "grade": "bad",
            "grade_reason": "no chunks retrieved",
            "trace": _log(state, "grade_chunks: no chunks retrieved -> bad"),
        }

    chunks_text = "\n\n".join(
        f"[{c['source_file']} #{c['chunk_index']}] {c['text']}" for c in state["chunks"]
    )
    client = get_groq_client()
    resp = client.chat.completions.create(
        model=settings.groq_model,
        messages=[{"role": "user", "content": _GRADE_PROMPT.format(question=state["question"], chunks=chunks_text)}],
        temperature=0,
        response_format={"type": "json_object"},
    )
    parsed = json.loads(resp.choices[0].message.content)
    grade = parsed.get("grade", "bad")
    reason = parsed.get("reason", "")
    return {
        **state,
        "grade": grade,
        "grade_reason": reason,
        "trace": _log(state, f"grade_chunks: {grade} ({reason})"),
    }


def route_after_grade(state: AskState) -> Literal["generate_answer", "rewrite_query", "no_answer"]:
    if state["grade"] == "good":
        return "generate_answer"
    if state["loop_count"] < settings.max_retrieve_loops:
        return "rewrite_query"
    return "no_answer"


_REWRITE_PROMPT = """The following search query did not retrieve good enough \
document chunks to answer the user's question. Rewrite it as a single \
alternative search query that might retrieve better results - try different \
keywords, expand abbreviations, or make it more specific. Respond with ONLY \
the rewritten query text, nothing else.

Original question: {question}
Previous search query: {search_query}
Why the chunks weren't good enough: {reason}"""


def rewrite_query(state: AskState) -> AskState:
    client = get_groq_client()
    resp = client.chat.completions.create(
        model=settings.groq_model,
        messages=[{
            "role": "user",
            "content": _REWRITE_PROMPT.format(
                question=state["question"],
                search_query=state.get("search_query") or state["question"],
                reason=state["grade_reason"],
            ),
        }],
        temperature=0.3,
    )
    new_query = resp.choices[0].message.content.strip()
    return {
        **state,
        "search_query": new_query,
        "trace": _log(state, f"rewrite_query: '{new_query}'"),
    }


_ANSWER_PROMPT = """Answer the question using ONLY the information in the \
provided chunks. Do not use outside knowledge. If the chunks don't fully \
answer the question, say what you can from them and note what's missing - \
never invent facts, names, dates, or numbers that aren't in the chunks.

Question: {question}

Chunks (each tagged with its source file and chunk number):
{chunks}

Write a concise answer. After each factual claim, note which chunk it came \
from like [source_file #chunk_index]."""


_CITATION_MARKER = re.compile(r"\[([^\[\]#]+?)\s*#(\d+)\]")


def generate_answer(state: AskState) -> AskState:
    chunks_text = "\n\n".join(
        f"[{c['source_file']} #{c['chunk_index']}] {c['text']}" for c in state["chunks"]
    )
    client = get_groq_client()
    resp = client.chat.completions.create(
        model=settings.groq_model,
        messages=[{"role": "user", "content": _ANSWER_PROMPT.format(question=state["question"], chunks=chunks_text)}],
        temperature=0,
    )
    answer = resp.choices[0].message.content.strip()

    # Citations should reflect what the answer actually used, not every
    # chunk we happened to retrieve. Parse the [source_file #chunk_index]
    # markers the prompt asked the LLM to include, and only cite those -
    # falling back to "cite everything retrieved" only if parsing finds
    # nothing (e.g. the model forgot to add markers), so a well-formed
    # answer never ends up with an empty citations list.
    chunk_by_key = {(c["source_file"], c["chunk_index"]): c for c in state["chunks"]}
    cited_keys: list[tuple[str, int]] = []
    for source_file, idx_str in _CITATION_MARKER.findall(answer):
        key = (source_file.strip(), int(idx_str))
        if key in chunk_by_key and key not in cited_keys:
            cited_keys.append(key)

    used_chunks = [chunk_by_key[k] for k in cited_keys] if cited_keys else state["chunks"]
    citations: list[Citation] = [
        {"chunk_id": c["chunk_id"], "source_file": c["source_file"], "chunk_index": c["chunk_index"]}
        for c in used_chunks
    ]
    return {
        **state,
        "answer": answer,
        "citations": citations,
        "trace": _log(state, f"generate_answer: wrote answer, cited {len(citations)}/{len(state['chunks'])} retrieved chunks"),
    }


def no_answer(state: AskState) -> AskState:
    return {
        **state,
        "answer": "I can't find this in the provided documents.",
        "citations": [],
        "trace": _log(state, f"no_answer: gave up after {state['loop_count']} retrieve attempt(s)"),
    }


# ---- graph assembly --------------------------------------------------------


def build_graph():
    graph = StateGraph(AskState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade_chunks", grade_chunks)
    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node("generate_answer", generate_answer)
    graph.add_node("no_answer", no_answer)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade_chunks")
    graph.add_conditional_edges(
        "grade_chunks",
        route_after_grade,
        {"generate_answer": "generate_answer", "rewrite_query": "rewrite_query", "no_answer": "no_answer"},
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("generate_answer", END)
    graph.add_edge("no_answer", END)

    return graph.compile()


_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


def ask(question: str) -> AskState:
    initial_state: AskState = {
        "question": question,
        "search_query": question,
        "chunks": [],
        "grade": "",
        "grade_reason": "",
        "loop_count": 0,
        "answer": "",
        "citations": [],
        "trace": [],
    }
    return get_graph().invoke(initial_state)
