"""Turn a text reply like "1 E, 2 U, 3 M" into a ratings file for score_review.py.

Run from the repository root:
    python hackathon/collect/parse_text_ratings.py <reply.txt> [out.json]

Reads hackathon/run/review/clinician_numbering.json (number -> message id). Accepts
"1 E", "1-E", "1: u", "1. Emergency" in any mix of lines and commas. Numbers it cannot
read are reported, never guessed.
"""

import json
import re
import sys
from pathlib import Path

REVIEW = Path(__file__).parent.parent / "run" / "review"
LEVELS = {
    "e": "emergency",
    "u": "urgent",
    "m": "minor",
    "n": "none",
    "?": "unsure",
    "s": "unsure",
}


def main() -> None:
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    reply = Path(sys.argv[1]).read_text(encoding="utf-8")
    numbering = json.loads((REVIEW / "clinician_numbering.json").read_text())
    ratings: dict[str, str] = {}
    pattern = r"(\d+)\s*[.:)\-–=]*\s*(emergency|urgent|minor|none|no|unsure|[eumns?])(?![a-z])"
    for number, word in re.findall(pattern, reply, flags=re.IGNORECASE):
        level = LEVELS[word[0].lower()] if word[0] != "?" else "unsure"
        if number in numbering:
            ratings[numbering[number]] = level
        else:
            print(f"ignored unknown number {number}")
    missing = [n for n in numbering if numbering[n] not in ratings]
    out = Path(sys.argv[2]) if len(sys.argv) == 3 else REVIEW / "clinician_ratings.json"
    out.write_text(json.dumps(ratings, indent=1), encoding="utf-8")
    print(f"read {len(ratings)} ratings, {len(missing)} messages not rated -> {out}")


if __name__ == "__main__":
    main()
