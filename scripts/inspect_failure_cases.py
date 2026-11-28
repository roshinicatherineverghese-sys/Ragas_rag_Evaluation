
import json
from pathlib import Path

records = json.loads(
    Path("test_set/eval_records.json").read_text(
        encoding="utf-8"
    )
)

target_ids = {"WOLF-008", "DOC-007", "DOC-010"}

for record in records:
    if record["question_id"] not in target_ids:
        continue

    print("\n" + "=" * 65)
    print("QUESTION ID:", record["question_id"])
    print("QUESTION:", record["user_input"])
    print("ANSWER:", record["response"])
    print("REFERENCE:", record["reference"])

    contexts = record.get("retrieved_contexts", [])
    metadata = record.get("retrieval_metadata") or []

    for i, passage in enumerate(contexts):
        text = passage if isinstance(passage, str) else passage.get("text", "")
        meta = metadata[i] if i < len(metadata) else {}

        print(f"\n--- RETRIEVED PASSAGE {i + 1} ---")
        print("Source:", meta.get("source", "Unknown"))
        print("Page:", meta.get("page", "Unknown"))
        print("Text:", text[:650])

        if record["question_id"] == "WOLF-008":
            print(
                "Contains numeric weights:",
                "0.7" in text or "0.3" in text
            )

    print("=" * 65)
