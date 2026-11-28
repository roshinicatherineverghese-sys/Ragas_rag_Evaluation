"""Resumable Ragas 0.4 batch evaluation for LiteratureExplorer Assignment 2.

Uses saved endpoint responses only. Never calls the LiteratureExplorer endpoint.
Caches successful scores, records judge failures separately, and skips those
failures on subsequent runs unless --retry-failed is explicitly requested.

For Windows + Conda suro:
    python evaluate_batch_fixed.py --limit 20
"""
import argparse
import asyncio
import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.embeddings.base import embedding_factory
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / '.env')
INPUT = ROOT / 'test_set' / 'eval_records.json'
OUTPUT = ROOT / 'results' / 'batch_ragas_scores.json'
SUMMARY = ROOT / 'results' / 'batch_ragas_scores.csv'
FAILURES = ROOT / 'results' / 'batch_ragas_failures.json'
METRICS = ('context_precision', 'context_recall', 'answer_relevancy', 'faithfulness')


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
    temp.replace(path)


def save_scores(out, records):
    write_json(OUTPUT, out)
    categories = {r['question_id']: r.get('question_type', '') for r in records}
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['question_id', 'question_type', *METRICS])
        for qid, values in out['scores'].items():
            writer.writerow([qid, categories.get(qid, ''), *[
                values.get(m, '') for m in METRICS
            ]])


async def main():
    parser = argparse.ArgumentParser(description='Resumable Ragas evaluation with failure logging.')
    parser.add_argument('--limit', type=int, default=2)
    parser.add_argument('--retry-failed', action='store_true',
                        help='Explicitly attempt previously failed metrics once again.')
    args = parser.parse_args()
    if not 1 <= args.limit <= 100:
        parser.error('--limit must be between 1 and 100')

    all_records = json.loads(INPUT.read_text(encoding='utf-8'))
    records = all_records[:args.limit]
    if not records:
        raise RuntimeError('No records found. Run build_eval_records.py first.')

    base_url = os.getenv('LEHMUS_BASE_URL', '').rstrip('/')
    api_key = os.getenv('LEHMUS_API_KEY', '')
    if not base_url or not api_key:
        raise RuntimeError('Missing Lehmus settings in local .env')

    judge_model = os.getenv('LEHMUS_JUDGE_MODEL', 'wnofibsjlomanbprgbdp')
    embed_model = os.getenv('LEHMUS_EMBED_MODEL', 'sxnzyzvwqxurdogkfxoe')
    # Ragas llm_factory defaults to 1024 output tokens; longer prompts may
    # require more structured-response tokens for Faithfulness.
    max_tokens = int(os.getenv('LEHMUS_JUDGE_MAX_TOKENS', '4096'))
    if not 256 <= max_tokens <= 8192:
        raise ValueError('LEHMUS_JUDGE_MAX_TOKENS must be between 256 and 8192')

    if OUTPUT.exists():
        out = json.loads(OUTPUT.read_text(encoding='utf-8'))
        if (out.get('judge_model'), out.get('embed_model')) != (judge_model, embed_model):
            raise RuntimeError('Judge or embedding model changed. Keep results in separate files.')
    else:
        out = {'judge_model': judge_model, 'embed_model': embed_model, 'scores': {}}

    failures = json.loads(FAILURES.read_text(encoding='utf-8')) if FAILURES.exists() else {}

    print(f'Running {len(records)} records. Judge token limit: {max_tokens}.')
    print('Existing successes are cached. Failed metrics are logged and skipped on later runs.')

    async with AsyncOpenAI(api_key=api_key, base_url=base_url,
                           timeout=120.0, max_retries=0) as client:
        judge = llm_factory(judge_model, provider='openai', client=client,
                            max_tokens=max_tokens)
        embeds = embedding_factory('openai', model=embed_model, client=client)
        scorers = {
            'context_precision': ContextPrecision(llm=judge),
            'context_recall': ContextRecall(llm=judge),
            'answer_relevancy': AnswerRelevancy(llm=judge, embeddings=embeds),
            'faithfulness': Faithfulness(llm=judge),
        }

        for r in records:
            qid = r['question_id']
            scores = out['scores'].setdefault(qid, {})
            if not r.get('reference') or not r.get('retrieved_contexts'):
                print(f'{qid}: missing reference or contexts; skipping reference-based evaluation')
                continue

            arguments = {
                'context_precision': {'user_input': r['user_input'], 'reference': r['reference'],
                                      'retrieved_contexts': r['retrieved_contexts']},
                'context_recall': {'user_input': r['user_input'], 'reference': r['reference'],
                                   'retrieved_contexts': r['retrieved_contexts']},
                'answer_relevancy': {'user_input': r['user_input'], 'response': r['response']},
                'faithfulness': {'user_input': r['user_input'], 'response': r['response'],
                                 'retrieved_contexts': r['retrieved_contexts']},
            }

            for name in METRICS:
                key = f'{qid}/{name}'
                if name in scores:
                    print(f'{key}: cached {scores[name]:.4f}')
                    continue
                if key in failures and not args.retry_failed:
                    print(f'{key}: previously failed; skipped (use --retry-failed to retry)')
                    continue

                print(f'{key}...', flush=True)
                try:
                    result = await scorers[name].ascore(**arguments[name])
                    value = float(result.value)
                    if not 0.0 <= value <= 1.0:
                        raise ValueError(f'Metric returned an invalid score: {value}')
                except Exception as error:
                    failures[key] = {
                        'type': type(error).__name__,
                        'message': str(error)[:500],
                        'checked_at_utc': datetime.now(timezone.utc).isoformat(),
                        'judge_model': judge_model,
                        'max_tokens': max_tokens,
                    }
                    write_json(FAILURES, failures)
                    print(f'  FAILED: {type(error).__name__} (recorded; continuing)')
                    continue

                scores[name] = value
                failures.pop(key, None)
                write_json(FAILURES, failures)
                save_scores(out, all_records)
                print(f'  {value:.4f} (saved)')

    save_scores(out, all_records)
    completed = sum(1 for r in records for m in METRICS if m in out['scores'].get(r['question_id'], {}))
    missing = len(records)*len(METRICS) - completed
    print(f'Finished: {completed}/{len(records)*len(METRICS)} metric scores; {missing} missing.')
    print(f'Scores: {SUMMARY}')
    print(f'Failure log: {FAILURES}')
    print('Do not interpret missing scores as zeros.')


if __name__ == '__main__':
    asyncio.run(main())
