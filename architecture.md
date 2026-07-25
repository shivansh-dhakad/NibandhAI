# Architecture

This document walks through how a request flows through NibandhAI, end to
end: frontend → Flask → LangGraph → local Ollama model → back to the
browser, plus how history is persisted.

## High-level overview

```
 ┌────────────────────┐        POST /api/evaluate/stream        ┌──────────────────┐
 │   Browser (static)  │ ───────────────────────────────────────▶│   Flask server    │
 │ index.html/scripts.js│         NDJSON progress stream ◀────────│    server.py       │
 └────────────────────┘                                          └─────────┬────────┘
                                                                            │ build_graph(llm)
                                                                            ▼
                                                                  ┌──────────────────┐
                                                                  │  LangGraph graph   │
                                                                  │      graph.py       │
                                                                  └─────────┬────────┘
                                                                            │ .invoke(prompt)
                                                                            ▼
                                                                  ┌──────────────────┐
                                                                  │   Ollama (local)   │
                                                                  │  e.g. qwen3:8b     │
                                                                  └──────────────────┘
```

Nothing here talks to the internet except the browser loading fonts; the
model inference happens entirely against your local Ollama instance.

## Components

### 1. Frontend (`static/`)

Plain HTML/CSS/JS, no build step, served directly by Flask as static files.

- `index.html` — the essay form, a loading view, a history view, and a
  results view. Only one of these four sections is visible at a time
  (toggled via the `hidden` attribute).
- `scripts.js` — all client logic: form validation, submitting to the
  streaming endpoint, rendering the progress feed, rendering results
  (shared between a fresh evaluation and reopening a history entry), and
  the history list/detail views.
- `style.css` — visual design (a "graded exam paper" aesthetic).

### 2. Web server (`server.py`)

A thin Flask app. Its jobs are: validate input, build a fresh LangGraph
instance bound to a local `ChatOllama` client, run it, shape the result into
the JSON the frontend expects, and persist a copy to history. It holds no
long-lived state between requests — a new graph is compiled per request.

### 3. Preprocessing (`preprocess.py`)

Runs first, before any LLM calls. Pure Python, no model involved:

- **Normalization** — Unicode NFKC normalization, line-ending and
  whitespace cleanup.
- **Sentence splitting** — a regex-based splitter that protects common
  abbreviations (`Dr.`, `etc.`, `Govt.`, …) and decimal points (`10.5%`)
  from being mistaken for sentence boundaries.
- **Paragraph splitting** — splits on blank lines, falling back to
  single-newline splitting if the essay was pasted without blank-line
  separation.
- **Sentence tagging** — every sentence gets an ID like `P5-S2` (paragraph
  5, sentence 2). These IDs are what the rubric evaluators cite as evidence,
  and what the frontend displays under "Evidence" on each dimension card.
- **Metadata detection** — flags whether the essay contains quotes,
  statistics, questions, or bullet points (currently computed but not yet
  surfaced in the evaluation prompts — available for future rubric use).

### 4. The evaluation graph (`graph.py`, built with LangGraph)

This is the core of the system. `build_graph(llm)` builds and compiles a
graph shaped like this:

```
                 ┌── topic_evaluation ──┐
                 ├── scope ──────────────┤
                 ├── relevance ───────────┤
                 ├── introduction ────────┤
                 ├── logical_organization ┤
 preprocess ──▶  ├── coherence ───────────┼──▶ aggregate ──▶ judge ──▶ final_report ──▶ END
                 ├── analytical_depth ────┤
                 ├── multidimensional_coverage
                 ├── examples ────────────┤
                 ├── arguments ───────────┤
                 ├── balance ─────────────┤
                 ├── originality ─────────┤
                 ├── language ────────────┤
                 ├── conclusion ──────────┤
                 └── overall_consistency ─┘
```

**State.** The graph's shared state (`UPSC`, a `TypedDict`) carries the
topic/essay, the preprocessing output (paragraphs, sentence tags, word
counts), and downstream results. The `evaluations` field is
`Annotated[list[EvaluationRecord], operator.add]` — LangGraph's reducer
mechanism, meaning each of the 15 evaluator nodes can independently append
its one record to the list without clobbering the others, even though they
all write to the same state key concurrently.

**Step 1 — `preprocess`.** Wraps `preprocess_essay()` as a graph node.

**Step 2 — 15 rubric evaluators, fanned out in parallel.** Each rubric
(defined in the `RUBRICS` dict — name, what to score, what *not* to score)
gets its own node built by `make_evaluation_node()`. Each node:

1. Builds a prompt containing only that dimension's focus/exclusion rules,
   the topic, and the full sentence-tagged essay.
2. Calls the LLM with `.with_structured_output(EvaluationSchema)`, which
   forces a structured response: `scores` (0-10), `confidence` (0-1),
   `reasoning`, `strengths`/`weaknesses`/`suggestions` (bullet lists), and
   `evidence` (a list of `{sentence_id, quote}` pairs).
3. Returns `{"evaluations": [record]}`, which the `operator.add` reducer
   merges into the shared list.

Because all 15 nodes are wired as separate outgoing edges from
`preprocess`, LangGraph schedules them to run concurrently rather than one
after another — this is what makes the "burst" of progress events in the UI
look bursty rather than perfectly sequential; it's genuinely parallel work.

**Step 3 — `aggregate`.** Pure Python, no LLM call. Waits for all 15
evaluations (LangGraph only runs a join node once every incoming edge has
fired), then computes:
- `weighted_score` — mean of the 15 dimension scores.
- `avg_confidence` — mean of the 15 self-rated confidences.
- `flagged_low` — dimensions scoring below 5.
- `flagged_low_confidence` — dimensions with confidence below 0.5.

**Step 4 — `judge`.** One more LLM call, `.with_structured_output(JudgeVerdict)`,
given all 15 evaluations at once. It looks across them for contradictions
(one dimension praising something another criticizes), score/reasoning
mismatches, suggestions with no corresponding weakness, and claims with no
evidence entry. Returns `{consistent, issues[], notes}`.

**Step 5 — `final_report`.** A last LLM call (plain text, not structured)
that's given the aggregated scores and all 15 evaluations, and asked to
write a single constructive, exam-coach-style report — synthesizing across
dimensions rather than listing all 15 separately, and only mentioning the
judge's flagged issues if `consistent` is `False`.

### 5. Streaming progress (`server.py`, `/api/evaluate/stream`)

`compiled.invoke(...)` (used by the plain `/api/evaluate`) blocks until the
*entire* graph finishes and returns the final state in one go — no visibility
into what's happening while it runs. The streaming endpoint instead uses
`compiled.stream(input, stream_mode="updates")`, which yields a small dict
the moment each node finishes, e.g. `{"coherence": {...that node's output...}}`.

Since there's no checkpointer configured (each request is stateless), the
server can't ask LangGraph for the final merged state afterwards — so it
reconstructs it manually as updates arrive: each `evaluations` update is
appended to a running list (mirroring the `operator.add` reducer used inside
the graph), and every other key is merged into a running `state` dict. Once
the stream ends, that reconstructed state is exactly the graph's final
output, and it's shaped and saved to history the same way `/api/evaluate`
does.

**Wire format.** The response is `application/x-ndjson` — one JSON object
per line, flushed as it's produced:

```jsonc
{"type": "progress", "node": "coherence", "label": "Scored: Coherence", "completed": 6, "total": 19}
...
{"type": "done", "result": { ...same shape as POST /api/evaluate... }}
```

or, on failure:

```jsonc
{"type": "error", "message": "Could not reach the local Ollama instance — is `ollama serve` running? (...)"}
```

`total` is `1 (preprocess) + 15 (rubrics) + 3 (aggregate, judge, final_report) = 19`.

The frontend reads the response body with `res.body.getReader()`, decodes
chunks incrementally, splits on newlines (buffering any incomplete trailing
line until the next chunk arrives), and updates the loading text/step
counter on every `progress` event.

### 6. History (`data/history.json`)

A single JSON array, newest entry first. Each entry is the full result
(topic, essay text, all 15 evaluations, aggregation, judge verdict, final
report) plus an `id` (UUID4 hex) and `created_at` timestamp. Two views are
exposed:

- `GET /api/history` returns a lightweight summary per entry (topic, date,
  score, word count, model) — enough to render the history list without
  shipping every essay's full report over the wire.
- `GET /api/history/<id>` returns one full entry on demand, when the user
  actually opens it.

This is intentionally simple (a flat file, rewritten in full on every save)
since it's built for single-user local use, not concurrent access.

## Request lifecycle (streaming evaluation)

1. User submits the form → `scripts.js` `POST`s `{topic, essay}` to
   `/api/evaluate/stream`.
2. `server.py` validates input, builds a `ChatOllama` client and a fresh
   compiled graph, and starts streaming `compiled.stream(...)` as a
   generator-backed Flask `Response`.
3. As each node finishes, the server yields one NDJSON `progress` line; the
   browser updates the loading text immediately (no buffering, via the
   `X-Accel-Buffering: no` / `Cache-Control: no-cache` headers).
4. Once `final_report` completes, the server shapes the accumulated state
   into the response payload, appends it to `data/history.json`, and yields
   a final `done` line containing that payload.
5. The browser renders the results view from the `done` payload — the exact
   same `renderResults()` function used when reopening a history entry.

## Extending the system

- **Add a rubric dimension** — add an entry to `RUBRICS` in `graph.py` with
  a `name`, `focus`, and `exclude`. `build_graph()` automatically wires it
  into the fan-out/fan-in and the streaming progress labels pick it up via
  `_label_for_node()` with no other changes needed.
- **Swap the model provider** — `_build_llm()` in `server.py` is the only
  place that constructs the LLM client; `graph.py` only depends on it
  exposing `.with_structured_output(...)` and `.invoke(...)` (the standard
  LangChain chat model interface), so swapping `ChatOllama` for another
  LangChain-compatible chat model is a localized change.
- **Swap history storage** — `_load_history()` / `_save_history()` /
  `_append_history()` in `server.py` are the only functions that touch
  `data/history.json`; replacing them with a real database means changing
  those three functions only.