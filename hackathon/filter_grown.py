"""Clean the generated dataset before training.

Run from the repository root: python hackathon/filter_grown.py

Reads hackathon/run/grown.jsonl, keeps a row only if:
- the completion is JSON with exactly the four keys and passes the schema
  (red flags from the allowed list only);
- a red flag comes with at least one active symptom;
- no symptom is in two lists;
- the sentence is not a held-out or research/data sentence (exact, after normalising);
- the sentence is not a duplicate.
Seed rows are always kept. Writes hackathon/run/clean.csv (text, response) and
prints what was dropped and why, plus the language mix.
"""

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from triage.schemas import SymptomExtraction  # noqa: E402

RUN = HERE / "run"
KEYS = {"active_symptoms", "negated_symptoms", "past_symptoms", "red_flags"}
HINGLISH = re.compile(
    r"\b(hai|nahi|mujhe|mere|mera|ho raha|rahi|kar|aur|bahut|dard|bukhar|saans|seene|"
    r"khansi|pet|sar|ulti|khoon|behosh|zeher|chakkar|gale|naak)\b",
    re.I,
)
FRENCH = re.compile(
    r"\b(je|j'ai|mal|pas|ne|une|mon|ma|mes|avec|depuis|et|douleur|fièvre|toux|"
    r"poitrine|ventre|gorge|le|la|les|du|des|est|suis)\b|[éèêàçôù]",
    re.I,
)


def normalise(text: str) -> str:
    return " ".join(text.lower().split())


def language(text: str) -> str:
    h, f = len(HINGLISH.findall(text)), len(FRENCH.findall(text))
    if h >= 2 and h >= f:
        return "hi"
    if f >= 2:
        return "fr"
    return "en"


def blocked_sentences() -> set[str]:
    blocked = set()
    for name in ("heldout_test.jsonl", "heldout2_test.jsonl", "heldout3_test.jsonl"):
        path = HERE / "data" / name
        if path.exists():
            for line in open(path, encoding="utf-8"):
                blocked.add(normalise(json.loads(line)["text"]))
    for path in (ROOT / "research" / "data").glob("*.tsv"):
        with open(path, encoding="utf-8") as file:
            for row in csv.DictReader(file, delimiter="\t"):
                blocked.add(normalise(row["text"]))
    return blocked


def check(completion: str) -> tuple[SymptomExtraction | None, str]:
    try:
        data = json.loads(completion)
    except (TypeError, ValueError):
        return None, "not json"
    if not isinstance(data, dict) or set(data) != KEYS:
        return None, "wrong keys"
    try:
        found = SymptomExtraction.model_validate(data)
    except ValueError:
        return None, "schema (e.g. bad red flag)"
    active = {s.strip().lower() for s in found.active_symptoms}
    if found.red_flags and not active:
        return None, "red flag without active symptom"
    seen = [
        s.strip().lower() for key in sorted(KEYS - {"red_flags"}) for s in data[key]
    ]
    if len(seen) != len(set(seen)):
        return None, "symptom in two lists"
    if any(not isinstance(s, str) or not s.strip() for s in seen):
        return None, "empty symptom"
    return found, ""


def main() -> None:
    seed_texts = {
        normalise(r["text"])
        for r in csv.DictReader(
            open(HERE / "data" / "seed_train.csv", encoding="utf-8")
        )
    }
    blocked = blocked_sentences()
    dropped: Counter = Counter()
    kept, used = [], set()

    source = sys.argv[1] if len(sys.argv) > 1 else "grown.jsonl"
    target = sys.argv[2] if len(sys.argv) > 2 else "clean.csv"
    for line in open(RUN / source, encoding="utf-8"):
        row = json.loads(line)
        text = row.get("enhanced_prompt") or row.get("original_prompt") or ""
        completion = row.get("enhanced_completion") or row.get("original_completion")
        key = normalise(text)
        if not text.strip():
            dropped["empty prompt"] += 1
            continue
        if key in blocked:
            dropped["overlaps held-out/research"] += 1
            continue
        if key in used:
            dropped["duplicate"] += 1
            continue
        found, why = check(completion)
        if found is None and key not in seed_texts:
            dropped[why] += 1
            continue
        used.add(key)
        # Re-serialise so every row has the same key order and spacing.
        kept.append((text.strip(), found.model_dump_json() if found else completion))

    with open(RUN / target, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["text", "response"])
        writer.writerows(kept)

    langs = Counter(language(text) for text, _ in kept)
    flags = Counter()
    empty = 0
    for _, response in kept:
        data = json.loads(response)
        flags.update(data["red_flags"])
        empty += not any(data[k] for k in KEYS)
    print(f"kept {len(kept)} rows; dropped {sum(dropped.values())}: {dict(dropped)}")
    print("language mix (heuristic):", dict(langs))
    print("red flags:", dict(flags))
    print("rows with no findings:", empty)


if __name__ == "__main__":
    main()
