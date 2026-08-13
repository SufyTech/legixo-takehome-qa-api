# LangGraph map

```mermaid
graph TD;
    __start__([start]):::first
    retrieve(retrieve)
    grade_chunks(grade_chunks)
    rewrite_query(rewrite_query)
    generate_answer(generate_answer)
    no_answer(no_answer)
    __end__([end]):::last

    __start__ --> retrieve
    retrieve --> grade_chunks
    grade_chunks -.good.-> generate_answer
    grade_chunks -.bad, loops left.-> rewrite_query
    grade_chunks -.bad, loops used up.-> no_answer
    rewrite_query --> retrieve
    generate_answer --> __end__
    no_answer --> __end__
```

(This diagram is generated straight from the compiled graph — see the
`draw_mermaid()` call noted at the bottom of this file — so it can't drift
out of sync with the code.)

## Nodes

| Node | What it does |
|---|---|
| `retrieve` | Embeds the current search query (the original question, or a rewritten one) and searches Pinecone for the top-k most similar chunks. Increments `loop_count`. |
| `grade_chunks` | Asks the LLM: "are these chunks actually good enough to answer this question?" Returns `good` or `bad` with a reason. **This is the required branch point.** |
| `rewrite_query` | Only reached when grading says `bad` and there are loops left. Asks the LLM to rephrase the question for better recall, then loops back to `retrieve`. |
| `generate_answer` | Writes the final answer using only the retrieved chunks, with inline `[source_file #chunk_index]` citations. |
| `no_answer` | Reached once the loop budget runs out (or nothing was ever found). Returns an honest "can't find this in the documents" instead of guessing. |

## The loop and its limit

`grade_chunks` → `rewrite_query` → `retrieve` → `grade_chunks` can repeat, but
`retrieve` increments `loop_count` every time it runs, and
`route_after_grade` only sends the graph to `rewrite_query` while
`loop_count < MAX_RETRIEVE_LOOPS` (default `2`, set in `.env`). Once that
budget is used up, a `bad` grade routes straight to `no_answer` instead of
looping again — so the graph always terminates in at most
`MAX_RETRIEVE_LOOPS` retrieve attempts.

## Regenerating the diagram

```python
from app.graph import build_graph
print(build_graph().get_graph().draw_mermaid())
```
