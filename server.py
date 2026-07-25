import json
import os
import traceback
import uuid
from datetime import datetime, timezone

from flask import Flask, Response, request, jsonify, send_from_directory
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
import ollama

from graph import build_graph, RUBRICS

load_dotenv()

app = Flask(__name__, static_folder="static", static_url_path="")



DATA_DIR = os.environ.get("NIBANDHAI_DATA_DIR", os.path.join(os.path.dirname(__file__), "data"))
HISTORY_PATH = os.path.join(DATA_DIR, "history.json")
DEFAULT_LOCAL_MODEL = os.environ.get("DEFAULT_LOCAL_MODEL", "qwen3:4b")
LOCAL_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")


def _build_llm(model: str) -> ChatOllama:
    model_name = (model or DEFAULT_LOCAL_MODEL).strip()
    if not model_name:
        raise ValueError("No model specified.")
    return ChatOllama(model=model_name, base_url=LOCAL_BASE_URL)


# history storage

def _load_history() -> list:
    if not os.path.exists(HISTORY_PATH):
        return []
    try:
        with open(HISTORY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return []


def _save_history(entries: list) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)


def _append_history(record: dict) -> None:
    entries = _load_history()
    entries.insert(0, record)  # newest first
    _save_history(entries)


# shared result shaping 

TOTAL_STEPS = 1 + len(RUBRICS) + 3  # preprocess + 15 rubrics + aggregate + judge + final_report


def _label_for_node(node_name: str) -> str:
    if node_name == "preprocess":
        return "Preprocessing essay — splitting into paragraphs and sentences"
    if node_name in RUBRICS:
        return f"Scored: {RUBRICS[node_name]['name']}"
    if node_name == "aggregate":
        return "Aggregating scores across all 15 dimensions"
    if node_name == "judge":
        return "Cross-checking evaluations for contradictions"
    if node_name == "final_report":
        return "Writing the examiner's report"
    return node_name


def _shape_and_save(result: dict, essay: str, resolved_model: str) -> dict:
    """Build the API response payload and persist a copy to history."""
    response_payload = {
        "topic": result["topic"],
        "word_count": result["word_count"],
        "paragraph_count": result["paragraph_count"],
        "evaluations": result["evaluations"],
        "aggregation": result["aggregation"],
        "judge_verdict": result["judge_verdict"],
        "final_report": result["final_report"],
        "model": resolved_model,
    }

    history_record = dict(response_payload)
    history_record["id"] = uuid.uuid4().hex
    history_record["essay"] = essay
    history_record["created_at"] = datetime.now(timezone.utc).isoformat()
    try:
        _append_history(history_record)
    except OSError:
        traceback.print_exc()  # history save failures shouldn't break the response

    response_payload["id"] = history_record["id"]
    response_payload["created_at"] = history_record["created_at"]
    return response_payload


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/local-models", methods=["GET"])
def local_models():
    """Best-effort list of models already pulled on the local Ollama instance."""
    try:
        client = ollama.Client(host=LOCAL_BASE_URL)
        models = client.list().get("models", [])
        names = [m.get("model") or m.get("name") for m in models]
        return jsonify({"models": [n for n in names if n]})
    except Exception:
        return jsonify({"models": [], "error": "Could not reach local Ollama instance."}), 200


@app.route("/api/evaluate", methods=["POST"])
def evaluate():
    data = request.get_json(force=True, silent=True) or {}

    topic = (data.get("topic") or "").strip()
    essay = (data.get("essay") or "").strip()
    model = (data.get("model") or "").strip()

    if not topic:
        return jsonify({"error": "Topic is required."}), 400
    if not essay:
        return jsonify({"error": "Essay text is required."}), 400

    resolved_model = model or DEFAULT_LOCAL_MODEL

    try:
        llm = _build_llm(model)
        print(f"[evaluate] model={resolved_model} base_url={LOCAL_BASE_URL}")
        compiled = build_graph(llm)
        result = compiled.invoke({"topic": topic, "essay": essay})
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        traceback.print_exc()
        hint = "Could not reach the local Ollama instance — is `ollama serve` running?"
        return jsonify({"error": f"{hint} ({e})"}), 502

    return jsonify(_shape_and_save(result, essay, resolved_model))


@app.route("/api/evaluate/stream", methods=["POST"])
def evaluate_stream():
    """Runs the graph via .stream() and emits one JSON line per node as it
    actually completes, so the frontend can show real progress instead of
    a canned loading message. Each line is one of:
      {"type": "progress", "node": ..., "label": ..., "completed": n, "total": N}
      {"type": "error", "message": ...}
      {"type": "done", "result": {...same shape as POST /api/evaluate...}}
    """
    data = request.get_json(force=True, silent=True) or {}

    topic = (data.get("topic") or "").strip()
    essay = (data.get("essay") or "").strip()
    model = (data.get("model") or "").strip()

    if not topic or not essay:
        return jsonify({"error": "Topic and essay text are required."}), 400

    resolved_model = model or DEFAULT_LOCAL_MODEL

    def generate():
        try:
            llm = _build_llm(model)
            print(f"[evaluate/stream] model={resolved_model} base_url={LOCAL_BASE_URL}")
            compiled = build_graph(llm)
            state: dict = {}
            evaluations: list = []
            completed = 0

            for step in compiled.stream({"topic": topic, "essay": essay}, stream_mode="updates"):
                for node_name, node_output in step.items():
                    node_output = dict(node_output or {})
                    if "evaluations" in node_output:
                        evaluations.extend(node_output.pop("evaluations"))
                    state.update(node_output)

                    completed += 1
                    yield json.dumps({
                        "type": "progress",
                        "node": node_name,
                        "label": _label_for_node(node_name),
                        "completed": completed,
                        "total": TOTAL_STEPS,
                    }) + "\n"

            state["evaluations"] = evaluations
            payload = _shape_and_save(state, essay, resolved_model)
            yield json.dumps({"type": "done", "result": payload}) + "\n"

        except Exception as e:
            traceback.print_exc()
            hint = "Could not reach the local Ollama instance — is `ollama serve` running?"
            yield json.dumps({"type": "error", "message": f"{hint} ({e})"}) + "\n"

    response = Response(generate(), mimetype="application/x-ndjson")
    response.headers["Cache-Control"] = "no-cache"
    response.headers["X-Accel-Buffering"] = "no"  
    return response


@app.route("/api/history", methods=["GET"])
def history_list():
    """Lightweight summaries only — full report/evaluations are fetched on demand."""
    entries = _load_history()
    summaries = [
        {
            "id": e.get("id"),
            "topic": e.get("topic"),
            "created_at": e.get("created_at"),
            "weighted_score": (e.get("aggregation") or {}).get("weighted_score"),
            "word_count": e.get("word_count"),
            "model": e.get("model"),
        }
        for e in entries
    ]
    return jsonify({"history": summaries})


@app.route("/api/history/<entry_id>", methods=["GET"])
def history_detail(entry_id):
    entries = _load_history()
    for e in entries:
        if e.get("id") == entry_id:
            return jsonify(e)
    return jsonify({"error": "Not found."}), 404


@app.route("/api/history/<entry_id>", methods=["DELETE"])
def history_delete(entry_id):
    entries = _load_history()
    remaining = [e for e in entries if e.get("id") != entry_id]
    if len(remaining) == len(entries):
        return jsonify({"error": "Not found."}), 404
    _save_history(remaining)
    return jsonify({"deleted": entry_id})


if __name__ == "__main__":
    app.run(debug=True, port=5000)