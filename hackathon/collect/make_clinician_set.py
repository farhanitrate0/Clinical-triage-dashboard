"""Build a short blind set for a clinician (or medical student) to rate.

Run from the repository root, after a first rater has rated the review set:
    python hackathon/collect/make_clinician_set.py hackathon/run/review/my_ratings.json

The set holds every message where the first rater and our label disagreed (the cases
that most need an expert) plus an equal-sized random sample where they agreed, shuffled
so the expert cannot tell which is which. Ids are the same as in the review set.
Writes hackathon/run/review/clinician_set.jsonl (give this out) and keeps the
answers in review_key.json (do not show). Score the returned file with score_review.py.
"""

import json
import random
import sys
from pathlib import Path

REVIEW = Path(__file__).parent.parent / "run" / "review"


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    ratings = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    key = json.loads((REVIEW / "review_key.json").read_text(encoding="utf-8"))
    differ = [i for i, r in ratings.items() if r != "unsure" and r != key[i]["label"]]
    agree = [i for i, r in ratings.items() if r != "unsure" and r == key[i]["label"]]
    rng = random.Random(7)
    chosen = differ + rng.sample(agree, min(len(differ), len(agree)))
    rng.shuffle(chosen)
    with open(REVIEW / "clinician_set.jsonl", "w", encoding="utf-8") as file:
        for row_id in chosen:
            row = {"id": row_id, "text": key[row_id]["text"]}
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    # Plain-text version for someone on a phone or tablet: numbered list, reply by letter.
    numbering = {str(n): row_id for n, row_id in enumerate(chosen, 1)}
    (REVIEW / "clinician_numbering.json").write_text(
        json.dumps(numbering, indent=1), encoding="utf-8"
    )
    lines = [
        "Please rate how urgent each made-up message is, right now:",
        "E = emergency (needs emergency care now)",
        "U = urgent (see a doctor within hours to a day)",
        "M = minor (self-care or a routine visit)",
        "N = no current problem (not a symptom, resolved, or denied)",
        "? = not sure",
        "",
        "Reply like: 1 E, 2 U, 3 M, 4 N ... (any part is useful)",
        "",
    ]
    lines += [f"{n}. {key[row_id]['text']}" for n, row_id in enumerate(chosen, 1)]
    (REVIEW / "clinician_list.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"{len(chosen)} messages ({len(differ)} disagreements + the rest agreements)")


if __name__ == "__main__":
    main()
