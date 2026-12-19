"""Build a blind review set: text only for the rater, a separate key for scoring.

Run from the repository root: python hackathon/collect/make_review_set.py

Writes to hackathon/run/review/ (git-ignored):
- review_set.jsonl  {"id", "text"} shuffled, no labels, no source. Give this to the rater.
- review_key.json   id -> source, intended label. Do not open it before rating.

The set has all 180 held-out sentences (to check the gold answers) and 100 training rows
(to check the training labels), mixed together so the rater cannot tell which is which.
"""

import csv
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "hackathon" / "data"))

from cases import HELDOUT  # noqa: E402
from cases_extra import HELDOUT2  # noqa: E402

from triage.rules import assess  # noqa: E402
from triage.schemas import SymptomExtraction  # noqa: E402

LEVEL_TO_LABEL = {1: "emergency", 2: "emergency", 3: "urgent", 4: "minor", None: "none"}
TRAIN_PER_CLASS = {"emergency": 30, "urgent": 25, "minor": 20, "none": 25}


FRENCH_WORDS = {
    "je", "j", "suis", "mon", "mes", "une", "des", "les", "pas", "très", "avec",
    "depuis", "mal", "dans", "sur", "mais", "ça", "est", "ai", "elle", "il", "du",
    "au", "aux", "ma", "ne", "ni", "tout", "pour", "qui", "que", "plus", "fait",
}  # fmt: skip
FRENCH_SAFE = FRENCH_WORDS - {"ne", "ma", "il", "est", "ai", "du", "au", "plus", "mal"}
FRENCH_SAFE |= {"l", "un", "deux", "trois", "enfant", "eau", "bu", "bonjour", "merci"}
FRENCH_SAFE |= {"regardez", "bouche", "bras", "aidez", "vite", "nous", "travers"}


def is_french(text: str) -> bool:
    """Rough check used only to hide French rows from a rater who doesn't read it."""
    lowered = text.lower()
    if any(c in lowered for c in "éèêëàâçùûôîï"):
        return True
    return len(set(re.findall(r"[a-zà-ÿ]+", lowered)) & FRENCH_SAFE) >= 1


def main() -> None:
    rng = random.Random(20261219)
    rows = []
    for source, cases in (("heldout1", HELDOUT), ("heldout2", HELDOUT2)):
        for case in cases:
            rows.append((source, case[1], case[6]))

    by_label: dict[str, list[tuple[str, str]]] = {}
    with open(ROOT / "hackathon" / "run" / "train.csv", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            gold = SymptomExtraction.model_validate_json(row["response"])
            label = LEVEL_TO_LABEL[assess(gold).level]
            by_label.setdefault(label, []).append((row["text"], label))
    for label, count in TRAIN_PER_CLASS.items():
        for text, intended in rng.sample(by_label[label], count):
            rows.append(("train", text, intended))

    rng.shuffle(rows)
    out = ROOT / "hackathon" / "run" / "review"
    out.mkdir(parents=True, exist_ok=True)
    key = {}
    with open(out / "review_set.jsonl", "w", encoding="utf-8") as file:
        for number, (source, text, label) in enumerate(rows, 1):
            row_id = f"r{number:03d}"
            key[row_id] = {"source": source, "label": label, "text": text}
            file.write(
                json.dumps({"id": row_id, "text": text}, ensure_ascii=False) + "\n"
            )
    (out / "review_key.json").write_text(
        json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    # Same ids, French rows left out, for a rater who does not read French.
    kept = 0
    with open(out / "review_set_no_french.jsonl", "w", encoding="utf-8") as file:
        for row_id, item in key.items():
            if not is_french(item["text"]):
                kept += 1
                file.write(
                    json.dumps({"id": row_id, "text": item["text"]}, ensure_ascii=False)
                    + "\n"
                )
    # Check the rough detector against the known language of the held-out cases.
    known = {c[1]: c[0] for c in HELDOUT + HELDOUT2}
    wrong = [t for t, lang in known.items() if is_french(t) != (lang == "fr")]
    print(f"{len(rows)} rows -> {out / 'review_set.jsonl'}")
    print(f"{kept} rows without French -> {out / 'review_set_no_french.jsonl'}")
    print(f"French detector wrong on {len(wrong)} of {len(known)} known held-out rows")
    for text in wrong:
        print("  wrong:", text)


if __name__ == "__main__":
    main()
