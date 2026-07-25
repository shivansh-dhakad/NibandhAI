# NibandhAI

NibandhAI is a self-hosted UPSC essay evaluator. You paste a topic/quote and
your essay, and it grades the essay the way a real UPSC examiner panel would:
several independent readers each score one specific thing, a senior examiner
cross-checks their notes for contradictions, and then someone writes up the
final report. Here that panel is 15 independent LLM calls instead of 15
people, all running against a model on your own machine — nothing leaves
your computer.

For a deeper look at how the pieces fit together, see [architecture.md](architecture.md).

## Why it's built this way

A single LLM call asked to "grade this essay out of 100" tends to blur
everything together — a strong introduction can quietly buy forgiveness for
weak arguments later on, or one bad paragraph can drag down a score that
should reflect the essay as a whole. UPSC evaluation genuinely cares about
distinct qualities (does the essay understand the topic? is it balanced? is
the language correct?) that don't trade off against each other.

So NibandhAI splits grading into **15 independent rubric dimensions**
(topic understanding, scope, relevance, introduction quality, logical
organization, coherence, analytical depth, multi-dimensional coverage,
examples, arguments, balance, originality, language, conclusion quality,
overall consistency). Each dimension is scored by its own LLM call that only
sees that one rubric — it doesn't know how the essay scored on anything
else, and it's explicitly told what *not* to grade, to keep dimensions from
leaking into each other. A separate **judge** step then reads all 15
verdicts together and flags anything that looks contradictory (e.g. one
evaluator praising the essay's structure while another calls it
disorganized, or a score of 9 attached to reasoning that describes serious
flaws). Finally, a **report writer** step turns the structured scores and
the judge's notes into a single readable examiner's report.

## What you get

- **15-dimension rubric scoring**, each with a score, a confidence level,
  short reasoning, strengths/weaknesses/suggestions, and sentence-level
  evidence citations (e.g. `[P5-S2]`) pointing at the exact sentence a
  claim is based on.
- **A consistency judge** that reviews all 15 evaluations together and
  flags contradictions, score/reasoning mismatches, or unsupported claims.
- **A synthesized final report** in a constructive exam-coach tone.
- **Live progress while it runs** — the UI shows the actual pipeline step
  happening right now (e.g. "Scored: Analytical Depth", "Cross-checking
  evaluations for contradictions"), streamed from the backend as each
  step really finishes, not a canned loading message.
- **A history tab** — every evaluation is saved automatically, so you can
  come back later and reopen a full past report without re-running the
  model.
- **Fully local** — runs against your own [Ollama](https://ollama.com)
  install; your essays never leave your machine.

## Setup

```bash
pip install -r requirements.txt
```

You'll also need a local Ollama install:

```bash
ollama pull qwen3:8b
ollama serve
```

Any model that supports structured/tool output in Ollama will work — the
form defaults to `qwen3:8b` if you don't pull a different one.

## Running

```bash
python server.py
```

Then open `http://localhost:5000`.

## Configuration

Environment variables (all optional):

| Variable             | Default                   | What it does                                  |
|-----------------------|----------------------------|------------------------------------------------|
| `OLLAMA_LOCAL_URL`    | `http://localhost:11434`  | Where your local Ollama instance is listening. |
| `NIBANDHAI_DATA_DIR`  | `./data`                  | Folder where `history.json` is stored.         |

## Using it

1. Paste the topic/quote and the essay text, then click **Evaluate Essay**.
2. Watch the live progress line — it tracks the real pipeline: preprocessing
   → the 15 rubric evaluators (these run in parallel, so you'll see them
   land in a burst rather than strictly one at a time) → aggregation →
   judge → final report.
3. The results page shows an overall stamped score, confidence, judge
   verdict, the full report, and a card per rubric dimension you can expand
   for strengths/weaknesses/suggestions and evidence.
4. Switch to the **History** tab any time to revisit a past evaluation.

## API

| Endpoint                     | Method | Description                                                        |
|-------------------------------|--------|----------------------------------------------------------------------|
| `/api/evaluate`                | POST   | Runs the full pipeline, returns the complete result in one response. |
| `/api/evaluate/stream`         | POST   | Same pipeline, streamed as newline-delimited JSON progress events.   |
| `/api/local-models`            | GET    | Lists models already pulled on your local Ollama instance.          |
| `/api/history`                 | GET    | Lightweight list of past evaluations (topic, score, date).          |
| `/api/history/<id>`            | GET    | Full stored result for one past evaluation.                         |
| `/api/history/<id>`            | DELETE | Deletes one past evaluation.                                        |

See [architecture.md](architecture.md) for request/response shapes and the
streaming event protocol.

## Data & privacy

Every evaluation — topic, essay text, all 15 scored dimensions, the judge
verdict, and the final report — is saved to `data/history.json` on your own
disk so you can revisit it later. Nothing is sent anywhere except your local
Ollama instance. Delete `data/history.json` (or an individual entry via the
History tab) any time to remove saved essays.

## Known limitations

- Evaluation is essentially 18 sequential/parallel LLM calls (15 rubric
  evaluators + judge + report, on top of preprocessing), so on CPU-only
  local models this can take a while — a few minutes is normal for larger
  essays on smaller machines.
- History is a single flat JSON file, not a database — fine for personal,
  single-user use, but it isn't built for concurrent writers or large
  volumes of essays.
- No authentication — this is meant to run on your own machine, not be
  exposed on the open internet.

## Files

- `preprocess.py` — text normalization, paragraph/sentence splitting (with
  abbreviation- and decimal-aware sentence boundaries), sentence tagging
  (`P3-S2`), and metadata detection (quotes, statistics, questions, bullets).
- `graph.py` — the 15 rubric definitions, the LangGraph pipeline
  (`build_graph(llm)`), and the evaluation/aggregation/judge/report node
  logic.
- `server.py` — Flask app: `/api/evaluate`, `/api/evaluate/stream`,
  `/api/local-models`, `/api/history`, and static file serving.
- `static/` — the frontend (`index.html`, `style.css`, `scripts.js`).
- `data/history.json` — saved past evaluations (created automatically).
- `architecture.md` — a deeper walkthrough of how the pieces connect.