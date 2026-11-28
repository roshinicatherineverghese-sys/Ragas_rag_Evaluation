"""Convert successful LiteratureExplorer smoke-test outputs into a test-set draft.

Works with either:
  - raw_responses/smoke_test.json: list of route results, or
  - raw_responses/smoke_retrieval.json and smoke_generation.json.
No network requests are made.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw_responses"
OUTPUT = ROOT / "test_set" / "wolf_preview.json"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_entries():
    combined = RAW / "smoke_test.json"
    if combined.exists():
        data = read_json(combined)
        if not isinstance(data, list):
            raise ValueError("smoke_test.json should be a JSON list")
        return data
    files = [RAW / "smoke_retrieval.json", RAW / "smoke_generation.json"]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing files: " + ", ".join(missing))
    return [read_json(p) for p in files]


def success(entry):
    return entry.get("http_status", entry.get("status_code")) == 200


def find_entry(entries, is_generation):
    for item in entries:
        route = item.get("route", "")
        body = item.get("response", {})
        has_answer = isinstance(body, dict) and "choices" in body
        if is_generation == has_answer:
            return item
    raise ValueError("Could not find the necessary endpoint result")


def main():
    entries = load_entries()
    retrieval = find_entry(entries, is_generation=False)
    generation = find_entry(entries, is_generation=True)
    if not all(success(x) for x in (retrieval, generation)):
        raise ValueError("Expected HTTP 200 for both endpoint responses")

    generation_body = generation["response"]
    contexts = generation_body.get("contexts") or retrieval["response"].get("contexts", [])
    if not isinstance(contexts, list) or not contexts:
        raise ValueError("No retrieved contexts found")
    answer = generation_body["choices"][0]["message"]["content"]
    question = generation.get("question") or retrieval.get("question") or retrieval["response"].get("query")
    if not question or not answer:
        raise ValueError("Question or generated answer missing")

    record = {
        "question_id": "SMOKE-001",
        "question_type": "factual",
        "user_input": question,
        "response": answer,
        "retrieved_contexts": [c["text"] for c in contexts],
        "reference": None,
        "source_documents": sorted({c.get("source", "unknown") for c in contexts}),
        "retrieval_metadata": [
            {"source": c.get("source"), "page": c.get("page"), "score": c.get("score")}
            for c in contexts
        ],
        "retrieval_latency_seconds": retrieval.get("latency_seconds"),
        "generation_latency_seconds": generation.get("latency_seconds"),
        "note": "SMOKE TEST ONLY. Write and verify an independent reference from the cited original paper before calculating reference-based Ragas metrics.",
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps([record], indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {OUTPUT.relative_to(ROOT)}")
    print(f"Question: {question}")
    print(f"Retrieved contexts: {len(contexts)}")
    print(f"Source documents: {', '.join(record['source_documents'])}")
    print(f"Response length: {len(answer.split())} words")
    print("Reference: not yet verified. No Ragas scores computed.")


if __name__ == "__main__":
    main()
