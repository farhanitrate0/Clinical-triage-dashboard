"""Build train_v3.csv: the v2 training rows plus the validated Adaption Invent rows.

Run from the repository root:
    python hackathon/merge_v3.py

Drops any Invent row that is an exact or near-duplicate (word Jaccard >= 0.7) of
a held-out sentence in either held-out set, or of a row already in train.csv.
The held-out sets are never trained on.
"""

import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
RUN = HERE / "run"
HELD = [
    HERE / "data" / "heldout_test.jsonl",
    HERE / "data" / "heldout2_test.jsonl",
    HERE / "data" / "heldout3_test.jsonl",
]


def tokens(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"\w+", text.lower()))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def main() -> None:
    held = []
    for path in HELD:
        with open(path, encoding="utf-8") as f:
            held += [tokens(json.loads(x)["text"]) for x in f if x.strip()]
    import os

    base_file = os.environ.get("MERGE_BASE", "train.csv")
    add_file = os.environ.get("MERGE_ADD", "clean_invented.csv")
    out_file = os.environ.get("MERGE_OUT", "train_v3.csv")
    with open(RUN / base_file, encoding="utf-8", newline="") as f:
        base = list(csv.DictReader(f))
    with open(RUN / add_file, encoding="utf-8", newline="") as f:
        invented = list(csv.DictReader(f))

    seen = {tokens(r["text"]) for r in base}
    kept, near_held, near_train = [], 0, 0
    for row in invented:
        t = tokens(row["text"])
        if any(jaccard(t, h) >= 0.7 for h in held):
            near_held += 1
        elif t in seen or any(jaccard(t, s) >= 0.9 for s in seen):
            near_train += 1
        else:
            kept.append(row)
            seen.add(t)

    out = RUN / out_file
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "response"])
        writer.writeheader()
        writer.writerows(
            {"text": r["text"], "response": r["response"]} for r in base + kept
        )
    print(
        f"train {len(base)} + invented kept {len(kept)} "
        f"(dropped {near_held} near held-out, {near_train} near train) -> {len(base) + len(kept)} rows"
    )


if __name__ == "__main__":
    main()
