"""Shared labels, data loading and scoring for the experiments."""

import csv
from pathlib import Path

ROOT = Path(__file__).parent
# Ordered from least to most urgent.
LABELS = ["none", "minor", "urgent", "emergency"]


def load(name: str) -> list[dict[str, str]]:
    with open(ROOT / "data" / name, encoding="utf-8") as file:
        return list(csv.DictReader(file, delimiter="\t"))


def score(rows: list[dict[str, str]], predictions: list[str]) -> dict:
    """Accuracy, emergency recall and under-triage, overall and per language."""

    def subset(lang: str | None) -> dict:
        pairs = [
            (LABELS.index(row["label"]), LABELS.index(prediction))
            for row, prediction in zip(rows, predictions, strict=True)
            if lang in (None, row["lang"])
        ]
        emergency = LABELS.index("emergency")
        emergencies = [p for t, p in pairs if t == emergency]
        f1s = []
        for label in range(len(LABELS)):
            hits = sum(t == p == label for t, p in pairs)
            total = sum(t == label for t, _ in pairs) + sum(
                p == label for _, p in pairs
            )
            f1s.append(2 * hits / total if total else 0.0)
        return {
            "n": len(pairs),
            "accuracy": sum(t == p for t, p in pairs) / len(pairs),
            "macro_f1": sum(f1s) / len(f1s),
            "emergency_recall": sum(p == emergency for p in emergencies)
            / len(emergencies),
            "under_triage_rate": sum(p < t for t, p in pairs) / len(pairs),
        }

    languages = sorted({row["lang"] for row in rows})
    return {"overall": subset(None), **{lang: subset(lang) for lang in languages}}
