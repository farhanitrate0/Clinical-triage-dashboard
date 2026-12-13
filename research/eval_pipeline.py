"""Score the Gemini + rules pipeline on the test set.

Needs GOOGLE_API_KEY. Predictions are cached, so a rerun only retries failures.
Run from the repository root: python research/eval_pipeline.py
"""

import json
import sys
import time

from metrics import ROOT, load, score

sys.path.insert(0, str(ROOT.parent))

from triage.extraction import DEFAULT_MODEL, ExtractionError  # noqa: E402
from triage.pipeline import run_triage  # noqa: E402

LEVEL_TO_LABEL = {
    1: "emergency",
    2: "emergency",
    3: "urgent",
    4: "minor",
    None: "none",
}
CACHE = ROOT / "results" / "pipeline_cache.json"


def main() -> None:
    rows = load("test.tsv")
    CACHE.parent.mkdir(exist_ok=True)
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}

    for number, row in enumerate(rows, 1):
        if row["text"] in cache:
            continue
        for attempt in range(4):
            try:
                cache[row["text"]] = run_triage(row["text"]).model_dump()
                break
            except ExtractionError:
                time.sleep(15 * (attempt + 1))
        else:
            print(f"Gave up on sentence {number}")
            continue
        CACHE.write_text(
            json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        time.sleep(1)

    missing = sum(row["text"] not in cache for row in rows)
    if missing:
        raise SystemExit(f"{missing} sentences have no result; run again to retry")

    predictions = [LEVEL_TO_LABEL[cache[row["text"]]["level"]] for row in rows]
    result = {
        "model": DEFAULT_MODEL,
        "test_size": len(rows),
        "scores": score(rows, predictions),
        "errors": [
            {**row, "predicted": prediction}
            for row, prediction in zip(rows, predictions, strict=True)
            if row["label"] != prediction
        ],
    }
    path = ROOT / "results" / "pipeline.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["scores"], indent=2))
    for error in result["errors"]:
        print(f"{error['label']} -> {error['predicted']}: {error['text']}")


if __name__ == "__main__":
    main()
