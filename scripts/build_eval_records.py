"""Offline: build Ragas-compatible evaluation records from saved API responses.
No network requests. Only independently referenced answerable questions are included.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
QUESTIONS = ROOT/'test_set'/'question_candidates.csv'
EXPANSION_CANDIDATES = (
    ROOT/'test_set'/'LiteratureExplorer_12_expansion_all_source_verified.csv',
    ROOT/'test_set'/'question_expansion_all_source_verified.csv',
)
EXPANSION = next((p for p in EXPANSION_CANDIDATES if p.exists()), None)
CACHE = ROOT/'raw_responses'/'batch'
DEST = ROOT/'test_set'/'eval_records.json'

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))

def extract(q, retrieval, generation):
    answer = generation['response']['choices'][0]['message']['content']
    chunks = generation['response'].get('contexts')
    if not isinstance(chunks, list) or not chunks:
        raise ValueError('Chat response has no contexts; cannot establish grounding for faithfulness.')
    return {
        'question_id': q['question_id'], 'question_type': q['question_type'],
        'user_input': q['user_input'], 'reference': q['reference'],
        'reference_source': q['reference_source'],
        'source_documents': [q['source_document']] if q['source_document'] else [],
        'response': answer,
        'retrieved_contexts': [c['text'] for c in chunks if isinstance(c, dict) and 'text' in c],
        'retrieval_metadata': [{'source': c.get('source'), 'page': c.get('page'), 'score': c.get('score')} for c in chunks if isinstance(c, dict)],
        'context_provenance': 'chat_completions_response',
        'retrieval_latency_seconds': retrieval['latency_seconds'],
        'generation_latency_seconds': generation['latency_seconds'],
    }

def read_approved_questions():
    with QUESTIONS.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        original = list(reader)
    extra = []
    if EXPANSION is not None:
        with EXPANSION.open('r', encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != fields:
                raise ValueError('Expansion CSV columns do not match question_candidates.csv')
            extra = list(reader)

    accepted = {'verified', 'verified_primary', 'primary_source_verified'}
    seen = {}
    for row in original + extra:
        if row['review_status'].strip() not in accepted:
            continue
        if not row['reference'].strip() or not row['user_input'].strip():
            raise ValueError(f"{row['question_id']}: verified row missing reference or question")
        qid = row['question_id'].strip()
        if not qid:
            raise ValueError('Verified question has blank ID')
        if qid in seen:
            previous = seen[qid]
            if (previous['user_input'], previous['reference']) != (row['user_input'], row['reference']):
                raise ValueError(f'{qid}: conflicting duplicate question across the two CSVs')
            continue
        seen[qid] = row
    return list(seen.values())


def main():
    rows = read_approved_questions()
    output = []
    for q in rows:
        qid = q['question_id']
        if qid == 'SMOKE-001':
            preview = ROOT/'test_set'/'wolf_preview.json'
            if preview.exists():
                item = read_json(preview)[0]
                item.update({'question_id': qid, 'question_type': q['question_type'], 'reference': q['reference'],
                             'reference_source': q['reference_source'], 'source_documents': [q['source_document']],
                             'context_provenance': 'prior_smoke_generation_response'})
                output.append(item)
                print(f'{qid}: reused existing smoke record')
                continue
        r_path = CACHE/f'{qid}_context.json'
        c_path = CACHE/f'{qid}_chat.json'
        if not r_path.exists() or not c_path.exists():
            print(f'{qid}: no saved responses yet (skipping)')
            continue
        retrieval, generation = read_json(r_path), read_json(c_path)
        if retrieval.get('status_code') != 200 or generation.get('status_code') != 200:
            print(f'{qid}: non-200 response, skipping')
            continue
        try:
            result = extract(q, retrieval, generation)
        except (KeyError, IndexError, TypeError, ValueError) as e:
            print(f'{qid}: cannot convert: {e}')
            continue
        output.append(result)
        print(f'{qid}: ready, {len(result["retrieved_contexts"])} contexts')
    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Wrote {len(output)} evaluation records to {DEST}')

if __name__ == '__main__':
    main()
