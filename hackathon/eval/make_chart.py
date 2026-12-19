"""Draw hackathon/figures/results.png from the saved eval results (no model calls).

    python hackathon/eval/make_chart.py [model-name]   # default tuned-v3

Left panel: the 180 AI-written held-out sentences (sets 1 and 2 pooled).
Right panel: the 41 human-typed Hinglish messages (set 3).
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
RESULTS = HERE / "results"
OUT = HERE.parent / "figures" / "results.png"


def overall(name: str) -> tuple[float, float, int]:
    data = json.loads((RESULTS / f"eval_{name}.json").read_text(encoding="utf-8"))
    o = data["levels"]["overall"]
    return o["accuracy"], o["emergency_recall"], o["n"]


def pooled(names: list[str]) -> tuple[float, float]:
    """Accuracy weighted by n; emergency recall weighted by emergencies (69 total)."""
    emerg = {"": 27, "-h2": 42}  # emergencies in set 1 and set 2
    acc = rec = n_all = e_all = 0.0
    for name, suffix in zip(names, ("", "-h2"), strict=True):
        a, r, n = overall(name)
        acc += a * n
        n_all += n
        rec += r * emerg[suffix]
        e_all += emerg[suffix]
    return acc / n_all, rec / e_all


def main() -> None:
    tuned = sys.argv[1] if len(sys.argv) > 1 else "tuned-v3"
    systems = [
        ("Untuned Qwen3.5-2B", "base", "#9aa0a6"),
        (f"Tuned ({tuned.removeprefix('tuned-')})", tuned, "#1a73e8"),
        ("Gemini 3.1 Flash-Lite (API)", "gemini", "#e37400"),
    ]
    panels = [
        ("180 AI-written held-out sentences\n(EN / Hinglish / FR)", "pooled"),
        ("41 human-typed Hinglish messages\n(set 3)", "-h3"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, (title, kind) in zip(axes, panels, strict=True):
        width = 0.26
        for i, (label, name, color) in enumerate(systems):
            if kind == "pooled":
                acc, rec = pooled([name, f"{name}-h2"])
            else:
                acc, rec, _ = overall(f"{name}-h3")
            xs = [0 + (i - 1) * width, 1 + (i - 1) * width]
            bars = ax.bar(xs, [acc * 100, rec * 100], width, label=label, color=color)
            for b in bars:
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    b.get_height() + 1,
                    f"{b.get_height():.0f}",
                    ha="center",
                    fontsize=9,
                )
        ax.set_xticks([0, 1], ["Accuracy (%)", "Emergency recall (%)"])
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, 110)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle(
        "Triage symptom extraction: level from the same rules for every model",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=160)
    print("saved", OUT)


if __name__ == "__main__":
    main()
