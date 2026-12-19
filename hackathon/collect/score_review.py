"""Compare a rater's blind levels with the intended labels.

Run from the repository root:
    python hackathon/collect/score_review.py <ratings.json>

`ratings.json` is the file the review tool exports: {"id": "emergency|urgent|minor|none|unsure"}.
Prints agreement and Cohen's kappa per source, the confusion table, and every
disagreement (so each can be fixed, dropped, or kept with a reason).
"""

import json
import sys
from collections import Counter
from pathlib import Path

KEY = Path(__file__).parent.parent / "run" / "review" / "review_key.json"
LABELS = ["emergency", "urgent", "minor", "none"]


def kappa(pairs: list[tuple[str, str]]) -> float:
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(left[label] * right[label] for label in LABELS) / (n * n)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    ratings = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    key = json.loads(KEY.read_text(encoding="utf-8"))
    groups: dict[str, list[tuple[str, str, str]]] = {}
    unsure = 0
    for row_id, rated in ratings.items():
        if rated == "unsure":
            unsure += 1
            continue
        item = key[row_id]
        groups.setdefault(item["source"], []).append((item["label"], rated, row_id))
    print(f"rated {len(ratings)}, unsure {unsure}")
    for source, rows in sorted(groups.items()):
        pairs = [(a, b) for a, b, _ in rows]
        agree = sum(a == b for a, b in pairs) / len(pairs)
        print(
            f"\n{source}: n={len(rows)} agreement={agree:.1%} kappa={kappa(pairs):.2f}"
        )
        table = Counter(pairs)
        print("  intended \\ you   " + "  ".join(f"{label:>9}" for label in LABELS))
        for a in LABELS:
            print(f"  {a:<15} " + "  ".join(f"{table[(a, b)]:>9}" for b in LABELS))
    print("\nDisagreements (intended -> you):")
    for source, rows in sorted(groups.items()):
        for intended, rated, row_id in rows:
            if intended != rated:
                print(
                    f"- [{source}] {row_id} {intended} -> {rated}: {key[row_id]['text']}"
                )


if __name__ == "__main__":
    main()
