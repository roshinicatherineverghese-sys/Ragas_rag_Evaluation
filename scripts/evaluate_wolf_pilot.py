"""One-record Ragas pilot for LiteratureExplorer Assignment 2.

Reads test_set/wolf_preview.json and uses only Lehmus judge/embedding APIs.
It does NOT call the LiteratureExplorer API again.
"""

import asyncio
import json
import os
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
load_dotenv(ROOT / ".env")


def require_env(name):
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing {name}. Add it to the local .env file.")
    return value


async def main():
    input_path = ROOT / "test_set" / "wolf_preview.json"
    if not input_path.exists():
        raise FileNotFoundError(f"Cannot find {input_path}")

    records = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or len(records) != 1:
        raise ValueError("Pilot input must contain exactly one evaluation record.")

    record = records[0]
    question = record["user_input"]
    answer = record["response"]
    contexts = record["retrieved_contexts"]
    reference = record.get("reference")
    if not reference or not contexts or not answer:
        raise ValueError("reference, retrieved_contexts, and response must be present.")

    base_url = require_env("LEHMUS_BASE_URL").rstrip("/")
    api_key = require_env("LEHMUS_API_KEY")
    judge_model = os.getenv("LEHMUS_JUDGE_MODEL", "wnofibsjlomanbprgbdp")
    embed_model = os.getenv("LEHMUS_EMBED_MODEL", "sxnzyzvwqxurdogkfxoe")

    output_path = ROOT / "results" / "wolf_pilot_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output = json.loads(output_path.read_text(encoding="utf-8"))
        if output.get("judge_model") != judge_model or output.get("embed_model") != embed_model:
            raise RuntimeError("Saved results use different models. Back up the old file before rerunning.")
    else:
        output = {
            "question_id": record["question_id"],
            "judge_model": judge_model,
            "embed_model": embed_model,
            "metric_scores": {},
        }

    # max_retries=0 avoids hidden, rapid client retries when the service is busy.
    async with AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=90.0,
        max_retries=0,
    ) as client:
        judge = llm_factory(judge_model, provider="openai", client=client)
        embeddings = embedding_factory("openai", model=embed_model, client=client)

        tests = [
            (
                "context_precision",
                ContextPrecision(llm=judge),
                {"user_input": question, "reference": reference, "retrieved_contexts": contexts},
            ),
            (
                "context_recall",
                ContextRecall(llm=judge),
                {"user_input": question, "reference": reference, "retrieved_contexts": contexts},
            ),
            (
                "answer_relevancy",
                AnswerRelevancy(llm=judge, embeddings=embeddings),
                {"user_input": question, "response": answer},
            ),
            (
                "faithfulness",
                Faithfulness(llm=judge),
                {"user_input": question, "response": answer, "retrieved_contexts": contexts},
            ),
        ]

        for name, scorer, arguments in tests:
            if name in output["metric_scores"]:
                print(f"{name}: cached = {output['metric_scores'][name]}")
                continue

            print(f"Running {name}...", flush=True)
            try:
                result = await scorer.ascore(**arguments)
                score = float(result.value)
            except Exception as error:
                print(f"{name} failed: {type(error).__name__}: {error}")
                print("Stop and check the error. Do not repeatedly rerun a failing metric.")
                return

            output["metric_scores"][name] = score
            output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
            print(f"{name}: {score:.4f} (saved)")

    print(f"\nPilot complete. Saved results to {output_path}")
    print("Scores are judge estimates, not an official grade or ground-truth correctness.")


if __name__ == "__main__":
    asyncio.run(main())
