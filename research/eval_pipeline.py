"""Score the Gemini + verification + rules pipeline on the test set.

Needs GOOGLE_API_KEY; GEMINI_MODEL picks the model. Predictions are cached per
model, so a rerun only asks for what is missing.
Run from the repository root: python research/eval_pipeline.py
"""

import json
import os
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
SECONDS_BETWEEN_REQUESTS = 4  # stays under free-tier per-minute limits


def main() -> None:
    model = os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
    rows = load("test.tsv")
    cache_path = ROOT / "results" / f"cache_{model}.json"
    cache_path.parent.mkdir(exist_ok=True)
    cache = (
        json.loads(cache_path.read_text(encoding="utf-8"))
        if cache_path.exists()
        else {}
    )

    for row in rows:
        if row["text"] in cache:
            continue
        for attempt in range(3):
            try:
                cache[row["text"]] = run_triage(row["text"]).model_dump()
                break
            except ExtractionError:
                time.sleep(30 * (attempt + 1))
        else:
            # Most likely the daily limit: stop instead of failing every sentence.
            raise SystemExit(f"Stopped at {len(cache)}/{len(rows)}; rerun later")
        cache_path.write_text(
            json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        time.sleep(SECONDS_BETWEEN_REQUESTS)

    results = [cache[row["text"]] for row in rows]
    predictions = [LEVEL_TO_LABEL[result["level"]] for result in results]
    report = {
        "model": model,
        "test_size": len(rows),
        "scores": score(rows, predictions),
        "retried": sum(result["attempts"] > 1 for result in results),
        "unverified": sum(bool(result["unresolved_issues"]) for result in results),
        "errors": [
            {**row, "predicted": prediction}
            for row, prediction in zip(rows, predictions, strict=True)
            if row["label"] != prediction
        ],
    }
    path = ROOT / "results" / f"pipeline_{model}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "errors"}, indent=2))
    for error in report["errors"]:
        print(f"{error['label']} -> {error['predicted']}: {error['text']}")


if __name__ == "__main__":
    main()
