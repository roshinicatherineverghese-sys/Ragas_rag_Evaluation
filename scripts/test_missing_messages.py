"""One controlled missing-messages test, separate from earlier error-handling results."""
import json
import os
import re
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()
base_url = os.getenv('RAG_BASE_URL', '').rstrip('/')
api_key = os.getenv('RAG_API_KEY', '')
if not base_url or not api_key:
    raise RuntimeError('Set RAG_BASE_URL and RAG_API_KEY in .env')

output = Path('results/error_handling_missing_messages.json')
output.parent.mkdir(parents=True, exist_ok=True)
if output.exists():
    raise SystemExit(f'Result already exists: {output}. No new request sent.')

start = time.perf_counter()
try:
    response = requests.post(
        base_url + '/v1/chat/completions',
        headers={'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'},
        json={},
        timeout=30,
    )
    seconds = round(time.perf_counter() - start, 3)
    try:
        body = response.json()
        if isinstance(body, dict):
            excerpt = body.get('detail', body.get('error', body.get('message', '')))
        else:
            excerpt = 'Non-object JSON response'
    except ValueError:
        excerpt = 'Non-JSON response; body not retained'
    excerpt = str(excerpt).replace(api_key, '[REDACTED_KEY]').replace(base_url, '[REDACTED_URL]')
    excerpt = re.sub(r'(?i)Bearer\s+[^\s,}\"\']+', 'Bearer [REDACTED]', excerpt)[:300]
    result = {
        'test': 'missing_messages',
        'route': '/v1/chat/completions',
        'status_code': response.status_code,
        'latency_seconds': seconds,
        'error_detail_excerpt': excerpt,
    }
except requests.RequestException as exc:
    result = {
        'test': 'missing_messages',
        'route': '/v1/chat/completions',
        'status_code': None,
        'error_type': type(exc).__name__,
    }
output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
print(json.dumps(result, indent=2, ensure_ascii=False))
print('Saved:', output)
