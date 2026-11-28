"""Offline summary of cached Ragas scores and endpoint responses; no API calls."""
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parent
SCORES=ROOT/'results'/'batch_ragas_scores.csv'
CACHE=ROOT/'raw_responses'/'batch'
OUT=ROOT/'results'/'offline_summary.txt'

def fmt(x):
    return 'N/A' if x is None else f'{x:.3f}'

def describe(v):
    if not v: return 'n=0'
    v=sorted(v)
    median=statistics.median(v)
    p90=v[min(len(v)-1, int(.9*(len(v)-1)))]
    return f'n={len(v)}; median={median:.3f}; min={v[0]:.3f}; max={v[-1]:.3f}; approx_p90={p90:.3f}'

def main():
    lines=['Offline LiteratureExplorer summary — generated only from saved data',
           'The pilot/batch is not an unbiased estimate of full collection performance.', '']
    if SCORES.exists():
        with SCORES.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
        metrics=['context_precision','context_recall','answer_relevancy','faithfulness']
        grouped=defaultdict(list)
        for r in rows: grouped[r.get('question_type','unknown')].append(r)
        lines.append('RAGAS BY QUESTION TYPE')
        for k,rs in sorted(grouped.items()):
            lines.append(f' {k}: n={len(rs)}')
            for metric in metrics:
                vals=[]
                for row in rs:
                    try: vals.append(float(row[metric]))
                    except (ValueError,TypeError,KeyError): pass
                lines.append(f'   {metric}: n={len(vals)}, mean={fmt(statistics.mean(vals) if vals else None)}')
    else:
        lines.append('No batch Ragas scores CSV found yet.')
    lines.extend(['','CACHED ENDPOINT LATENCY BY ROUTE'])
    by_route=defaultdict(list); status=defaultdict(lambda:defaultdict(int)); sources=set()
    for p in sorted(CACHE.glob('*.json')):
        try:
            rec=json.loads(p.read_text(encoding='utf-8'))
            route=rec.get('route','unknown')
            by_route[route].append(float(rec['latency_seconds']))
            status[route][str(rec.get('status_code','unknown'))]+=1
            for ch in rec.get('response',{}).get('contexts',[]):
                if isinstance(ch,dict) and ch.get('source'):sources.add(ch['source'])
        except (ValueError,KeyError,TypeError,UnicodeError):
            lines.append(f' WARN: could not parse {p.name}')
    for route,latencies in sorted(by_route.items()):
        lines.append(f' {route}: {describe(latencies)}; HTTP counts={dict(status[route])}')
    lines.append(f' Unique retrieved source file names in saved responses: {len(sources)}')
    lines.extend(['','Caveats: cached collection only; cold/warm cache not controlled; ' 
      'small samples and serial requests limit latency inference. ' 
      'Distinct retrieved filenames do not establish full 182-entry document coverage.'])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(OUT.read_text(encoding='utf-8'))

if __name__=='__main__':main()
