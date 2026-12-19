"""Validate the second held-out set and write heldout2_test.jsonl.

Run from the repository root: python hackathon/data/build_heldout2.py

Stops on any failure: bad schema, a gold answer the rules label differently, a
duplicate, or a sentence that matches (or nearly matches, word overlap 0.7 or more) any
training row, seed case or first held-out sentence.
"""

import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from build_data import LEVEL_TO_LABEL, normalise, research_sentences  # noqa: E402
from cases import HELDOUT, SEED  # noqa: E402
from cases_extra import HELDOUT2  # noqa: E402

from triage.rules import assess  # noqa: E402
from triage.schemas import SymptomExtraction  # noqa: E402


def words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def main() -> None:
    reference = {normalise(row[1]) for row in SEED + HELDOUT} | research_sentences()
    train = ROOT / "hackathon" / "run" / "train.csv"
    if train.exists():
        with open(train, encoding="utf-8", newline="") as file:
            reference |= {normalise(row["text"]) for row in csv.DictReader(file)}
    else:
        print("note: run/train.csv not found, training overlap not checked")
    reference_words = [words(text) for text in reference]

    problems, written, seen = [], [], set()
    for lang, text, active, negated, past, flags, intended in HELDOUT2:
        gold = SymptomExtraction(
            active_symptoms=active,
            negated_symptoms=negated,
            past_symptoms=past,
            red_flags=flags,
        )
        label = LEVEL_TO_LABEL[assess(gold).level]
        if label != intended:
            problems.append(f"rules give {label}, intended {intended}: {text}")
        key = normalise(text)
        if key in seen or key in reference:
            problems.append(f"duplicate or already in training/seed: {text}")
        seen.add(key)
        best = max(
            (jaccard(words(text), other) for other in reference_words), default=0
        )
        if best >= 0.7:
            problems.append(f"near-duplicate ({best:.2f}): {text}")
        written.append((lang, text, gold, label))

    if problems:
        print("\n".join(problems))
        raise SystemExit(f"{len(problems)} problem(s); nothing written")

    with open(HERE / "heldout2_test.jsonl", "w", encoding="utf-8") as file:
        for lang, text, gold, label in written:
            record = {
                "lang": lang,
                "text": text,
                "label": label,
                "gold": gold.model_dump(),
            }
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    counts: dict[str, int] = {}
    for _, _, _, label in written:
        counts[label] = counts.get(label, 0) + 1
    print(f"heldout2: {len(written)} cases {counts}. All checks passed.")


if __name__ == "__main__":
    main()
