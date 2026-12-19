"""Score an extraction backend on the held-out set.

Run from the repository root. Examples:

    # Gemini (needs GOOGLE_API_KEY)
    python hackathon/eval/eval_extraction.py --name gemini

    # Any OpenAI-compatible local server serving the base or the tuned model
    TRIAGE_BACKEND=local LOCAL_MODEL=<name> LOCAL_BASE_URL=http://localhost:11434/v1 \\
        python hackathon/eval/eval_extraction.py --name tuned

    # The whole app (extraction + verification loop + rules) instead of raw extraction
    python hackathon/eval/eval_extraction.py --name gemini-pipeline --pipeline

Answers are cached in hackathon/eval/results/cache_<name>.json, so a rerun only asks
for what is missing. Results go to results/eval_<name>.json.

Metrics, all on the same sentences:
- invalid_rate: answers that were not usable (API error, bad JSON, bad flag). Such a
  case is scored as "no level", which counts against emergency recall.
- label accuracy, emergency recall, under-triage rate: the rules applied to the
  model's findings, compared with the label the rules give the gold findings.
- red_flag_recall: of cases whose gold has red flags, the share where the model
  raised at least one of them.
- active_f1: micro F1 of current symptoms. A symptom matches if the normalised
  strings are equal, one contains the other, or at least half of their combined
  words are shared (so "chest pain" does not match "back pain").
- negation_f1, same matching, for denied symptoms.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))

from metrics import score  # noqa: E402

from triage.extraction import ExtractionError, extract_symptoms  # noqa: E402
from triage.rules import assess  # noqa: E402
from triage.schemas import SymptomExtraction  # noqa: E402

DATA = ROOT / "hackathon" / "data" / "heldout_test.jsonl"
RESULTS = HERE / "results"
LEVEL_TO_LABEL = {1: "emergency", 2: "emergency", 3: "urgent", 4: "minor", None: "none"}
STOPWORDS = {"of", "the", "a", "an", "in", "on", "mild", "severe"}


def words(term: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", term.lower()) if w not in STOPWORDS}


def same_symptom(a: str, b: str) -> bool:
    a, b = a.lower().strip(), b.lower().strip()
    if a == b or a in b or b in a:
        return True
    wa, wb = words(a), words(b)
    return bool(wa and wb) and len(wa & wb) / len(wa | wb) >= 0.5


def f1_counts(gold: list[str], predicted: list[str]) -> tuple[int, int, int]:
    """True positives, false positives, false negatives, one match per gold term."""
    unmatched = list(gold)
    tp = 0
    for term in predicted:
        match = next((g for g in unmatched if same_symptom(g, term)), None)
        if match is not None:
            unmatched.remove(match)
            tp += 1
    return tp, len(predicted) - tp, len(unmatched)


def f1(counts: list[tuple[int, int, int]]) -> float:
    tp = sum(c[0] for c in counts)
    fp = sum(c[1] for c in counts)
    fn = sum(c[2] for c in counts)
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0


def score_predictions(records: list[dict], predictions: list[dict | None]) -> dict:
    """`predictions[i]` is a SymptomExtraction dict, or None if unusable."""
    labels, active, negated, flag_cases = [], [], [], []
    for record, prediction in zip(records, predictions, strict=True):
        gold = record["gold"]
        if prediction is None:
            labels.append("none")
            predicted = {"active_symptoms": [], "negated_symptoms": [], "red_flags": []}
        else:
            found = SymptomExtraction.model_validate(prediction)
            labels.append(LEVEL_TO_LABEL[assess(found).level])
            predicted = prediction
        active.append(f1_counts(gold["active_symptoms"], predicted["active_symptoms"]))
        negated.append(
            f1_counts(gold["negated_symptoms"], predicted["negated_symptoms"])
        )
        if gold["red_flags"]:
            flag_cases.append(
                bool(set(gold["red_flags"]) & set(predicted["red_flags"]))
            )

    rows = [{"lang": r["lang"], "label": r["label"]} for r in records]
    return {
        "n": len(records),
        "invalid_rate": sum(p is None for p in predictions) / len(records),
        "red_flag_recall": sum(flag_cases) / len(flag_cases) if flag_cases else None,
        "active_f1": f1(active),
        "negation_f1": f1(negated),
        "levels": score(rows, labels),
    }


def load_records(path: Path = DATA) -> list[dict]:
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="label for cache and results")
    parser.add_argument("--pipeline", action="store_true", help="use the full app")
    parser.add_argument(
        "--pause", type=float, default=0.0, help="seconds between calls"
    )
    parser.add_argument(
        "--data", default=str(DATA), help="jsonl to score (default: held-out set)"
    )
    args = parser.parse_args()

    if args.pipeline:
        from triage.pipeline import run_triage

        def ask(text: str) -> dict:
            result = run_triage(text).model_dump()
            return {k: result[k] for k in SymptomExtraction.model_fields}

    else:

        def ask(text: str) -> dict:
            return extract_symptoms(text).model_dump()

    RESULTS.mkdir(exist_ok=True)
    cache_path = RESULTS / f"cache_{args.name}.json"
    cache = (
        json.loads(cache_path.read_text(encoding="utf-8"))
        if cache_path.exists()
        else {}
    )

    records = load_records(Path(args.data))
    for record in records:
        if record["text"] in cache:
            continue
        try:
            cache[record["text"]] = ask(record["text"])
        except ExtractionError:
            # Not cached: a rerun asks again. It scores as unusable this time.
            continue
        cache_path.write_text(
            json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        time.sleep(args.pause)

    predictions = [cache.get(r["text"]) for r in records]
    report = {
        "name": args.name,
        "pipeline": args.pipeline,
        **score_predictions(records, predictions),
    }
    report["misses"] = [
        {"text": r["text"], "lang": r["lang"], "gold_label": r["label"], "predicted": p}
        for r, p in zip(records, predictions, strict=True)
        if p is None
        or LEVEL_TO_LABEL[assess(SymptomExtraction.model_validate(p)).level]
        != r["label"]
    ]
    (RESULTS / f"eval_{args.name}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    overall = report["levels"]["overall"]
    print(
        f"{args.name}: n={report['n']} invalid={report['invalid_rate']:.1%}\n"
        f"  accuracy={overall['accuracy']:.1%} "
        f"emergency_recall={overall['emergency_recall']:.1%} "
        f"under_triage={overall['under_triage_rate']:.1%}\n"
        f"  red_flag_recall={report['red_flag_recall']:.1%} "
        f"active_f1={report['active_f1']:.3f}"
    )


if __name__ == "__main__":
    main()
