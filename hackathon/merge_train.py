"""Combine all training sources into one file, and split off a dev set.

Run from the repository root: python hackathon/merge_train.py

Sources, in order of trust:
1. the 48 hand-written seeds (always kept);
2. rows from hackathon/run/gemini_rows.jsonl, already validated by gen_gemini.py;
3. rows from Adaption's similar-row generation (clean.csv), kept only if they have at
   least one finding and the repo's verification checks raise no issue.

A random 150 Gemini rows (stratified by scenario) become the dev set
hackathon/run/dev.jsonl, same format as heldout_test.jsonl. They are NOT in the
training file. The dev set is for iterating; the held-out set is for the final report.
Writes hackathon/run/train.csv (text, response) and prints the mix.
"""

import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from triage.rules import assess  # noqa: E402
from triage.schemas import SymptomExtraction  # noqa: E402
from triage.verify import find_issues  # noqa: E402

RUN = HERE / "run"
LEVEL_TO_LABEL = {1: "emergency", 2: "emergency", 3: "urgent", 4: "minor", None: "none"}
DEV_SIZE = 150


def key(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def main() -> None:
    rng = random.Random(7)
    train, used = [], set()

    for row in csv.DictReader(open(HERE / "data" / "seed_train.csv", encoding="utf-8")):
        train.append((row["text"], row["response"], "seed"))
        used.add(key(row["text"]))

    by_scenario = defaultdict(list)
    for line in open(RUN / "gemini_rows.jsonl", encoding="utf-8"):
        row = json.loads(line)
        if key(row["text"]) not in used:
            by_scenario[row["scenario"].split(":")[0]].append(row)
    dev = []
    total = sum(len(v) for v in by_scenario.values())
    for rows in by_scenario.values():
        rng.shuffle(rows)
        take = max(5, round(DEV_SIZE * len(rows) / total))
        dev += rows[:take]
        for row in rows[take:]:
            train.append((row["text"], row["response"], f"gemini:{row['lang']}"))
            used.add(key(row["text"]))
    dev_keys = {key(r["text"]) for r in dev}
    used |= dev_keys

    adaption_kept = adaption_dropped = 0
    for row in csv.DictReader(open(RUN / "clean.csv", encoding="utf-8")):
        found = SymptomExtraction.model_validate_json(row["response"])
        has_findings = any(
            [
                found.active_symptoms,
                found.negated_symptoms,
                found.past_symptoms,
                found.red_flags,
            ]
        )
        if (
            key(row["text"]) in used
            or not has_findings
            or find_issues(row["text"], found)
        ):
            adaption_dropped += 1
            continue
        used.add(key(row["text"]))
        train.append((row["text"], row["response"], "adaption"))
        adaption_kept += 1

    rng.shuffle(train)
    with open(RUN / "train.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["text", "response"])
        writer.writerows((t, r) for t, r, _ in train)

    with open(RUN / "dev.jsonl", "w", encoding="utf-8") as file:
        for row in dev:
            gold = SymptomExtraction.model_validate_json(row["response"])
            label = LEVEL_TO_LABEL[assess(gold).level]
            record = {
                "lang": row["lang"],
                "text": row["text"],
                "label": label,
                "gold": gold.model_dump(),
            }
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"train {len(train)} rows, dev {len(dev)} rows")
    print("sources:", dict(Counter(s.split(":")[0] for _, _, s in train)))
    print(
        "gemini languages:",
        dict(Counter(s for _, _, s in train if s.startswith("gemini"))),
    )
    print(f"adaption rows kept {adaption_kept}, dropped {adaption_dropped}")
    labels = Counter()
    for _, response, _ in train:
        labels[
            LEVEL_TO_LABEL[
                assess(SymptomExtraction.model_validate_json(response)).level
            ]
        ] += 1
    print("label mix:", dict(labels))


if __name__ == "__main__":
    main()
