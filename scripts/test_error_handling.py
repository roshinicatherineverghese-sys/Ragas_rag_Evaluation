"""Small, controlled robustness checks for the LiteratureExplorer API.

Makes at most four requests, uses existing RAG_BASE_URL and RAG_API_KEY,
does not log credentials, does not retry failures, and does not overwrite prior results.
Run from the scripts project directory:
    python test_error_handling.py
"""

import json
import os
import re
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()
base_url = os.getenv("RAG_BASE_URL", "").rstrip("/")
api_key = os.getenv("RAG_API_KEY", "")

if not base_url or not api_key:
    raise RuntimeError("Set RAG_BASE_URL and RAG_API_KEY in your .env file")

out = Path("results/error_handling_tests.json")
out.parent.mkdir(parents=True, exist_ok=True)
if out.exists():
    raise SystemExit(f"Existing results found at {out}. Not sending requests or overwriting them.")

headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json",
}

# Invalid JSON is sent as a literal string using 'data', not 'json'.
tests = [
    ("empty_query", "/v1/context", {"query": ""}, False),
    ("missing_query", "/v1/context", {}, False),
    ("malformed_json", "/v1/context", '{"query":', True),
    ("missing_messages", "/v1/chat/completions", {}, False),
]


def redact(value):
    """Remove known credentials and minimize potential secret-bearing echoes."""
    s = str(value)
    s = s.replace(api_key, "[REDACTED_API_KEY]")
    s = s.replace(base_url, "[REDACTED_BASE_URL]")
    s = re.sub(r"(?i)Bearer\s+[^\s,}\"']+", "Bearer [REDACTED]", s)
    return s[:400]


results = []
for name, route, payload, is_malformed in tests:
    print(f"Testing {name} on {route} ...", flush=True)
    start = time.perf_counter()
    try:
        if is_malformed:
            response = requests.post(
                base_url + route, headers=headers, data=payload, timeout=30
            )
        else:
            response = requests.post(
                base_url + route, headers=headers, json=payload, timeout=30
            )
        latency = round(time.perf_counter() - start, 3)
        try:
            body = response.json()
            if isinstance(body, dict):
                summary = body.get("detail", body.get("error", body.get("message", "")))
            else:
                summary = "Non-object JSON response"
        except ValueError:
            summary = "Non-JSON response; body not retained"

        # Never save full responses or request headers in a shared assignment artifact.
        result = {
            "test": name,
            "route": route,
            "status_code": response.status_code,
            "latency_seconds": latency,
            "error_detail_excerpt": redact(summary),
        }
        results.append(result)
        print(f"  HTTP {response.status_code}; {latency:.3f}s", flush=True)
        if response.status_code in (429, 502, 503):
            print("  Temporary/rate-limit response: stopping without retry.")
            break
    except requests.RequestException as exc:
        results.append({
            "test": name,
            "route": route,
            "status_code": None,
            "error_type": type(exc).__name__,
        })
        print(f"  Network error ({type(exc).__name__}); stopping without retry.")
        break
    time.sleep(0.5)

out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Saved {len(results)} results to {out}")
print("Review error_detail_excerpt before including it in a public report.")
