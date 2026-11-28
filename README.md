# Roshini's LiteratureExplorer RAG Evaluation

University of Oulu - AI Engineering Assignment 2. This repository preserves Roshini's saved evaluation evidence and scripts. It contains 32 scored records (8 WOLF including SMOKE-001, 12 DOC, and 12 NEW) and four separate out-of-scope probes. Probes are excluded from Ragas scoring.

## Repository structure

```text
README.md
requirements.txt
.gitignore
scripts/
    *.py                           # collection, preparation, scoring and inspection
    test_set/
        question_candidates.csv    # 20 approved questions and 4 probes
        LiteratureExplorer_12_expansion_all_source_verified.csv  # 12 approved questions
        eval_records.json          # 32 prepared evaluation records
        wolf_preview.json          # saved SMOKE-001 record
        source_manifest.csv        # source catalog metadata
    raw_responses/
        smoke_test.json            # saved smoke retrieval and generation responses
        batch/                     # 70 JSON files: 31 scored pairs and 4 probe pairs
    results/
        batch_ragas_scores.csv
        batch_ragas_scores.json
        batch_ragas_failures.json
        offline_summary.txt
        error_handling_tests.json
        error_handling_missing_messages.json
        wolf_pilot_results.json
```

Draft expansion CSVs, obsolete starter documentation, and duplicate smoke files are omitted. Scripts are retained in their original folder so paths continue to work. The original source files and copied evaluation evidence have not been edited.

## Installation and private configuration

In Windows Anaconda Prompt, start at this repository's root:

```cmd
conda create -n roshini_rag_eval python=3.11 -y
conda activate roshini_rag_eval
python -m pip install -r requirements.txt
cd scripts
```

Alternatively, when already inside `scripts/`, install with `python -m pip install -r ..\requirements.txt`.

Configure a private `scripts/.env` using authorized credentials. Required settings for collection/system tests are `RAG_BASE_URL` and `RAG_API_KEY`; scoring requires `LEHMUS_BASE_URL` and `LEHMUS_API_KEY`. Set `LEHMUS_JUDGE_MODEL` and `LEHMUS_EMBED_MODEL` to the authorized models matching the saved score metadata. `LEHMUS_JUDGE_MAX_TOKENS` configures batch scoring (default 4096; accepted range 256-8192). Lehmus may require the university network/VPN. Never commit `.env`, API keys or authorization tokens. No credential template is included.

Dependencies follow the actual imports: `requests`, `python-dotenv`, `openai`, and the Ragas 0.4 API (`ragas>=0.4,<0.5`). These are compatibility requirements, not a record of exact installed versions. The original installed package versions were not captured; this is not a fully locked environment.

## Reproduce the workflow

Run every command below from `scripts/`. Saved outputs can be inspected without API credentials or new requests. Commands that regenerate records or summaries can overwrite those artifacts; preserve the committed evidence before rerunning. No evaluation requests are needed to review this submission.

### Collect questions and endpoint responses

```cmd
python collect_questions.py --limit 32
python collect_questions.py --limit 32 --run
```

Without `--run`, collection only previews approved questions. With it, the script calls `/v1/context` and `/v1/chat/completions` sequentially and caches JSON in `raw_responses/batch/`. It reuses SMOKE-001 from `test_set/wolf_preview.json`, so no separate batch pair exists for that record. Existing successful responses are reused; HTTP failures stop collection after the script's retries.

### Prepare records from saved responses

```cmd
python build_eval_records.py
```

Reads both final question CSVs, the batch cache and `wolf_preview.json`; writes `test_set/eval_records.json`. The saved file contains 32 scored records with reference answers, retrieved contexts and latency evidence.

The original smoke preparation helper can be run with:

```cmd
python prepare_records.py
```

This reads `raw_responses/smoke_test.json` and overwrites `test_set/wolf_preview.json` with a preliminary smoke record whose reference is unset. It is an earlier preparation step, unnecessary for the saved final evaluation; `build_eval_records.py` supplies the approved SMOKE-001 reference from the question CSV.

### Evaluate with Ragas

```cmd
python evaluate_batch.py --limit 2
python evaluate_batch.py --limit 32
```

Scores saved records with Lehmus; it does not call LiteratureExplorer. Metrics are Context Precision, Context Recall, Answer Relevancy and Faithfulness. Successful scores are cached; failed metrics are logged and skipped unless `--retry-failed` is supplied. Model settings must match existing score metadata. Outputs are `results/batch_ragas_scores.json`, `results/batch_ragas_scores.csv`, and `results/batch_ragas_failures.json`. Missing scores are not zero.

The earlier one-record pilot is retained:

```cmd
python evaluate_wolf_pilot.py
```

It reads `test_set/wolf_preview.json`, uses Lehmus, and saves `results/wolf_pilot_results.json`, reusing existing pilot scores. The pilot is separate from the final 32-record batch results.

### Summarize and inspect saved evidence

```cmd
python summarize_results.py
type results\offline_summary.txt
python inspect_failure_cases.py
```

The summary writes question-type metric means and descriptive cached endpoint latency statistics to `results/offline_summary.txt`. The inspection helper prints saved cases WOLF-008, DOC-007 and DOC-010 without changing files or making requests.

### Out-of-scope probes

```cmd
python collect_questions.py --include-probes --limit 36
python collect_questions.py --include-probes --limit 36 --run
```

Inspect the four `OOS-*` response pairs separately. Do not include them in the 32-question Ragas averages.

### Invalid-request checks

```cmd
python test_error_handling.py
python test_missing_messages.py
```

These scripts use LiteratureExplorer credentials and save `results/error_handling_tests.json` and `results/error_handling_missing_messages.json`. They exit without requests if their result file already exists. Preserve the saved logs; do not delete evidence just to rerun a test.

## Evidence and limitations

All seven result files are retained, including the earlier WOLF pilot. Scores and endpoint evidence are preserved as supplied, not regenerated for publication. Question approval labels and references are original evidence, not a new independent verification of the papers. Source catalog metadata and retrieved filenames may differ; preserve the WOLF catalog/index filename mismatch rather than assuming they match. This small, serial, cached evaluation does not establish full document coverage, load performance, or population-wide quality.
