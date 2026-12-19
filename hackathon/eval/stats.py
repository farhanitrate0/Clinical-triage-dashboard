"""Confidence intervals, error costs and paired tests from the cached answers.

Run from the repository root. Makes no model or API calls: it only re-reads
hackathon/eval/results/cache_*.json and the two held-out sets.

    python hackathon/eval/stats.py [tuned-v2]

Prints, for the 180 held-out sentences pooled: accuracy and emergency recall
with 95% intervals (Wilson / Clopper-Pearson), over- and under-triage, a
cost-weighted error, per-language numbers, and an exact McNemar test of the
tuned model against each other system.
"""

import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

from triage.rules import assess  # noqa: E402
from triage.schemas import SymptomExtraction  # noqa: E402

LEVEL_TO_LABEL = {1: "emergency", 2: "emergency", 3: "urgent", 4: "minor", None: "none"}
ORDER = {"none": 0, "minor": 1, "urgent": 2, "emergency": 3}
SETS = [("heldout_test.jsonl", ""), ("heldout2_test.jsonl", "-h2")]
SYSTEMS = ["base", "tuned-v2", "tuned-v3", "tuned-v4", "tuned-4b", "gemini"]


def load(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def predicted_label(prediction: dict | None) -> str:
    if prediction is None:
        return "none"
    return LEVEL_TO_LABEL[assess(SymptomExtraction.model_validate(prediction)).level]


def collect(system: str) -> list[dict]:
    rows = []
    for data_file, suffix in SETS:
        cache_path = HERE / "results" / f"cache_{system}{suffix}.json"
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        for record in load(ROOT / "hackathon" / "data" / data_file):
            rows.append(
                {
                    "text": record["text"],
                    "lang": record["lang"],
                    "gold": record["label"],
                    "pred": predicted_label(cache.get(record["text"])),
                }
            )
    return rows


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (centre - half, centre + half)


def binom_cdf(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    def bisect(f, lo=0.0, hi=1.0):
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) else (lo, mid)
        return (lo + hi) / 2

    low = 0.0 if k == 0 else bisect(lambda p: 1 - binom_cdf(k - 1, n, p) < alpha / 2)
    high = 1.0 if k == n else bisect(lambda p: binom_cdf(k, n, p) > alpha / 2)
    return (low, high)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * binom_cdf(min(b, c), n, 0.5))


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    correct = sum(r["gold"] == r["pred"] for r in rows)
    emergencies = [r for r in rows if r["gold"] == "emergency"]
    caught = sum(r["pred"] == "emergency" for r in emergencies)
    under = sum(ORDER[r["pred"]] < ORDER[r["gold"]] for r in rows)
    over = sum(ORDER[r["pred"]] > ORDER[r["gold"]] for r in rows)
    # Missing by one level costs 1, by two costs 3, by three costs 9; extra
    # urgency costs 1 per level (an unneeded escalation is cheap next to a miss).
    cost = 0
    for r in rows:
        gap = ORDER[r["gold"]] - ORDER[r["pred"]]
        cost += {1: 1, 2: 3, 3: 9}.get(gap, 0) if gap > 0 else -gap
    return {
        "n": n,
        "acc": (correct, n),
        "emerg": (caught, len(emergencies)),
        "under": (under, n),
        "over": (over, n),
        "cost_per_100": 100 * cost / n,
    }


def pct(k: int, n: int, interval) -> str:
    lo, hi = interval(k, n)
    return f"{100 * k / n:5.1f}% ({k}/{n}) 95% CI {100 * lo:.1f}-{100 * hi:.1f}"


def bootstrap_acc_gap(
    a: list[dict], b: list[dict], reps: int = 4000
) -> tuple[float, float]:
    rng = random.Random(0)
    idx = range(len(a))
    gaps = []
    for _ in range(reps):
        pick = [rng.choice(idx) for _ in idx]
        ga = sum(a[i]["gold"] == a[i]["pred"] for i in pick)
        gb = sum(b[i]["gold"] == b[i]["pred"] for i in pick)
        gaps.append(100 * (ga - gb) / len(pick))
    gaps.sort()
    return gaps[int(0.025 * reps)], gaps[int(0.975 * reps)]


def main() -> None:
    focus = sys.argv[1] if len(sys.argv) > 1 else "tuned-v2"
    data = {s: collect(s) for s in SYSTEMS}
    for name, rows in data.items():
        s = summarise(rows)
        print(f"\n== {name} (pooled held-out, n={s['n']})")
        print("accuracy        ", pct(*s["acc"], wilson))
        print("emergency recall", pct(*s["emerg"], clopper_pearson))
        print("under-triage    ", pct(*s["under"], wilson))
        print("over-triage     ", pct(*s["over"], wilson))
        print(f"cost per 100 sentences: {s['cost_per_100']:.1f}")
        for lang in ("en", "hi", "fr"):
            part = [r for r in rows if r["lang"] == lang]
            if not part:
                continue
            p = summarise(part)
            print(
                f"  {lang}: n={p['n']} acc {100 * p['acc'][0] / p['n']:.1f}%  "
                f"emergency {p['emerg'][0]}/{p['emerg'][1]}  under {p['under'][0]}"
            )
    print(f"\n== paired comparison, {focus} vs the others (exact McNemar, accuracy)")
    a = data[focus]
    for name, rows in data.items():
        if name == focus:
            continue
        only_a = sum(
            x["gold"] == x["pred"] and y["gold"] != y["pred"]
            for x, y in zip(a, rows, strict=True)
        )
        only_b = sum(
            x["gold"] != x["pred"] and y["gold"] == y["pred"]
            for x, y in zip(a, rows, strict=True)
        )
        lo, hi = bootstrap_acc_gap(a, rows)
        print(
            f"{focus} right & {name} wrong: {only_a}; reverse: {only_b}; "
            f"p={mcnemar_exact(only_a, only_b):.3f}; accuracy gap 95% bootstrap "
            f"{lo:+.1f} to {hi:+.1f} points"
        )
    misses = [r for r in a if r["gold"] == "emergency" and r["pred"] != "emergency"]
    print(f"\n{focus} missed emergencies ({len(misses)}):")
    for r in misses:
        print(f"  [{r['lang']}] predicted {r['pred']}: {r['text'][:110]}")


if __name__ == "__main__":
    main()
