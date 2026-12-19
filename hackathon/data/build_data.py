"""Validate the gold cases and write the files for upload and evaluation.

Run from the repository root: python hackathon/data/build_data.py

Checks, and stops on any failure:
- every gold answer fits the SymptomExtraction schema;
- the rules give each gold answer its intended label;
- no sentence appears twice, or in both SEED and HELDOUT, or in research/data/*.tsv.

Writes, next to this file:
- seed_train.jsonl   chat format (system, user, assistant), for fine-tuning
- seed_train.csv     text, lang, response, for Adaption's upload
- heldout_test.jsonl text, lang, label, gold extraction. Evaluation only.
"""

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from cases import HELDOUT, SEED  # noqa: E402

from triage.extraction import LOCAL_SYSTEM_PROMPT  # noqa: E402
from triage.rules import assess  # noqa: E402
from triage.schemas import SymptomExtraction  # noqa: E402

LEVEL_TO_LABEL = {1: "emergency", 2: "emergency", 3: "urgent", 4: "minor", None: "none"}


def normalise(text: str) -> str:
    return " ".join(text.lower().split())


def research_sentences() -> set[str]:
    sentences = set()
    for path in (ROOT / "research" / "data").glob("*.tsv"):
        with open(path, encoding="utf-8") as file:
            for row in csv.DictReader(file, delimiter="\t"):
                sentences.add(normalise(row["text"]))
    return sentences


def build(rows):
    built, problems = [], []
    for lang, text, active, negated, past, flags, intended in rows:
        gold = SymptomExtraction(
            active_symptoms=active,
            negated_symptoms=negated,
            past_symptoms=past,
            red_flags=flags,
        )
        label = LEVEL_TO_LABEL[assess(gold).level]
        if label != intended:
            problems.append(f"rules give {label}, intended {intended}: {text}")
        built.append((lang, text, gold, label))
    return built, problems


def main() -> None:
    seed, problems = build(SEED)
    heldout, more = build(HELDOUT)
    problems += more

    seen: dict[str, str] = {}
    for name, rows in (("seed", seed), ("heldout", heldout)):
        for _, text, _, _ in rows:
            key = normalise(text)
            if key in seen:
                problems.append(f"duplicate ({seen[key]} and {name}): {text}")
            seen[key] = name
    for key in research_sentences() & set(seen):
        problems.append(f"overlaps research/data ({seen[key]}): {key}")

    if problems:
        print("\n".join(problems))
        raise SystemExit(f"{len(problems)} problem(s); nothing written")

    with open(HERE / "seed_train.jsonl", "w", encoding="utf-8") as file:
        for lang, text, gold, _ in seed:
            messages = [
                {"role": "system", "content": LOCAL_SYSTEM_PROMPT},
                {"role": "user", "content": text},
                {"role": "assistant", "content": gold.model_dump_json()},
            ]
            file.write(
                json.dumps({"lang": lang, "messages": messages}, ensure_ascii=False)
                + "\n"
            )

    with open(HERE / "seed_train.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["text", "lang", "response"])
        for lang, text, gold, _ in seed:
            writer.writerow([text, lang, gold.model_dump_json()])

    with open(HERE / "heldout_test.jsonl", "w", encoding="utf-8") as file:
        for lang, text, gold, label in heldout:
            record = {
                "lang": lang,
                "text": text,
                "label": label,
                "gold": gold.model_dump(),
            }
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"seed: {len(seed)} cases, heldout: {len(heldout)} cases. All checks passed.")


if __name__ == "__main__":
    main()
