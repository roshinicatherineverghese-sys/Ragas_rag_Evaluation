"""LiteratureExplorer: sequential, cached batch collection. No API secrets in outputs.
Run with --run to authorize network requests; without --run it only previews work.
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / '.env')
QUESTIONS = ROOT / 'test_set' / 'question_candidates.csv'
# Optional additional questions. The original CSV is never overwritten.
EXPANSION_CANDIDATES = (
    ROOT / 'test_set' / 'LiteratureExplorer_12_expansion_all_source_verified.csv',
    ROOT / 'test_set' / 'question_expansion_all_source_verified.csv',
)
EXPANSION = next((path for path in EXPANSION_CANDIDATES if path.exists()), None)
CACHE = ROOT / 'raw_responses' / 'batch'

def read_questions(include_probes=False):
    """Combine the original CSV with approved NEW-* questions, without duplicates.

    The new CSV may use primary_source_verified; older rows may use
    verified or verified_primary. Unreviewed rows are never sent to the API.
    """
    with QUESTIONS.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames
        original = list(reader)

    expansion_rows = []
    if EXPANSION is not None:
        with EXPANSION.open('r', encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != columns:
                raise ValueError('Expansion CSV has different columns from question_candidates.csv')
            expansion_rows = list(reader)

    accepted = {'verified', 'verified_primary', 'primary_source_verified'}
    if include_probes:
        accepted.add('probe')

    selected = []
    known = {}
    for row in original + expansion_rows:
        if row['review_status'].strip() not in accepted or not row['user_input'].strip():
            continue
        if row['review_status'].strip() != 'probe' and not row['reference'].strip():
            raise ValueError(f"{row['question_id']}: verified row is missing its reference")
        qid = row['question_id'].strip()
        if not qid:
            raise ValueError('Question row has no question_id')
        if qid in known:
            old = known[qid]
            if (old['user_input'], old['reference']) != (row['user_input'], row['reference']):
                raise ValueError(f'{qid}: conflicting duplicate question across the two CSVs')
            continue
        known[qid] = row
        selected.append(row)
    return selected

def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)

def fetch(session, base_url, api_key, route, payload, file_path, question_id, kind):
    if file_path.exists():
        status = json.loads(file_path.read_text(encoding='utf-8')).get('status_code')
        if status != 200:
            print(f'{question_id} {kind}: cached HTTP {status}, not a successful response; STOP')
            return False
        print(f'{question_id} {kind}: cached')
        return True
    endpoint = base_url + route
    for attempt in range(3):
        start = time.perf_counter()
        try:
            response = session.post(
                endpoint,
                headers={'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'},
                json=payload, timeout=90,
            )
            seconds = round(time.perf_counter() - start, 3)
            try:
                body = response.json()
            except ValueError:
                body = {'raw_text': response.text[:5000]}
            result = {'question_id': question_id, 'route': route,
                      'status_code': response.status_code,
                      'latency_seconds': seconds, 'response': body}
            if response.status_code in (429, 502):
                if attempt < 2:
                    delay = 7 * (2 ** attempt)
                    print(f'{question_id} {kind}: HTTP {response.status_code}; sleeping {delay}s')
                    time.sleep(delay)
                    continue
                print(f'{question_id} {kind}: HTTP {response.status_code}; stopping (no success cached)')
                return False
            # Cache HTTP error responses as evidence, but do not mark them as successful.
            write_json(file_path, result)
            print(f'{question_id} {kind}: HTTP {response.status_code}, {seconds}s (saved)')
            return response.ok
        except requests.RequestException as ex:
            print(f'{question_id} {kind}: network error ({type(ex).__name__}) - STOP')
            return False
    return False

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true', help='Actually make API requests')
    parser.add_argument('--limit', type=int, default=2, help='Number of question rows to consider (default 2)')
    parser.add_argument('--include-probes', action='store_true', help='Also collect out-of-scope questions')
    args = parser.parse_args()
    if args.limit < 1 or args.limit > 100:
        parser.error('limit must be between 1 and 100')
    questions = read_questions(args.include_probes)[:args.limit]
    print(f'Selected {len(questions)} rows, up to {len(questions)*2} endpoint requests before caching.')
    for q in questions:
        print(' -', q['question_id'], ':', q['user_input'])
    if not args.run:
        print('DRY RUN only. Add --run to collect responses.')
        return
    base_url = os.getenv('RAG_BASE_URL', '').rstrip('/')
    api_key = os.getenv('RAG_API_KEY', '')
    if not (base_url.startswith('https://') and api_key and api_key != 'YOUR_KEY'):
        raise RuntimeError('Valid RAG_BASE_URL and RAG_API_KEY must be set in local .env')
    session = requests.Session()
    for q in questions:
        qid = q['question_id']
        if qid == 'SMOKE-001' and (ROOT/'test_set'/'wolf_preview.json').exists():
            print('SMOKE-001: reusing prior wolf_preview.json (no extra requests).')
            continue
        question = q['user_input']
        # Each route is explicitly tested. For generation Ragas uses the contexts returned with /chat/completions.
        if not fetch(session, base_url, api_key, '/v1/context', {'query': question},
                     CACHE/f'{qid}_context.json', qid, 'retrieval'):
            print('Stopping: retrieval request failed.')
            return
        if not fetch(session, base_url, api_key, '/v1/chat/completions',
                     {'messages': [{'role': 'user', 'content': question}]},
                     CACHE/f'{qid}_chat.json', qid, 'generation'):
            print('Stopping: generation request failed.')
            return
    print('Collection complete. Raw JSON files are saved in raw_responses/batch/')

if __name__ == '__main__':
    main()
