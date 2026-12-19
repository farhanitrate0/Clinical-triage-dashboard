"""Turn results/eval_*.json into one markdown table for the model card.

Run from the repository root: python hackathon/eval/compare.py [name ...]
With no names, every results/eval_*.json is included, in file order.
Writes hackathon/eval/results/COMPARISON.md and prints it.
"""

import json
import sys
from pathlib import Path

RESULTS = Path(__file__).parent / "results"


def pct(value) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def main() -> None:
    names = sys.argv[1:] or sorted(
        p.stem.removeprefix("eval_") for p in RESULTS.glob("eval_*.json")
    )
    if not names:
        raise SystemExit("No results yet: run eval_extraction.py first")
    header = [
        "Model",
        "n",
        "Invalid",
        "Accuracy",
        "Emergency recall",
        "Under-triage",
        "Red-flag recall",
        "Active F1",
    ]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name in names:
        report = json.loads((RESULTS / f"eval_{name}.json").read_text(encoding="utf-8"))
        overall = report["levels"]["overall"]
        cells = [
            name,
            str(report["n"]),
            pct(report["invalid_rate"]),
            pct(overall["accuracy"]),
            pct(overall["emergency_recall"]),
            pct(overall["under_triage_rate"]),
            pct(report["red_flag_recall"]),
            f"{report['active_f1']:.3f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    table = "\n".join(lines) + "\n"
    (RESULTS / "COMPARISON.md").write_text(table, encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
