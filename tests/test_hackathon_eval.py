"""The held-out data and the scoring maths, without any model."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "hackathon" / "eval"))

import eval_extraction as ev  # noqa: E402


def records():
    return ev.load_records()


def test_perfect_answers_score_perfectly():
    data = records()
    report = ev.score_predictions(data, [r["gold"] for r in data])
    overall = report["levels"]["overall"]
    assert overall["accuracy"] == 1.0
    assert overall["emergency_recall"] == 1.0
    assert overall["under_triage_rate"] == 0.0
    assert report["active_f1"] == 1.0
    assert report["red_flag_recall"] == 1.0
    assert report["invalid_rate"] == 0.0


def test_unusable_answers_count_against_emergency_recall():
    data = records()
    report = ev.score_predictions(data, [None] * len(data))
    assert report["invalid_rate"] == 1.0
    assert report["levels"]["overall"]["emergency_recall"] == 0.0
    assert report["red_flag_recall"] == 0.0


def test_empty_findings_under_triage_every_emergency():
    data = records()
    empty = {
        "active_symptoms": [],
        "negated_symptoms": [],
        "past_symptoms": [],
        "red_flags": [],
    }
    report = ev.score_predictions(data, [empty] * len(data))
    assert report["levels"]["overall"]["emergency_recall"] == 0.0
    assert report["levels"]["overall"]["under_triage_rate"] > 0.3


def test_symptom_matching_is_lenient_about_wording_only():
    assert ev.same_symptom("chest pain", "severe chest pain")
    assert ev.same_symptom("difficulty breathing", "breathing difficulty")
    assert not ev.same_symptom("chest pain", "back pain")
    assert not ev.same_symptom("fever", "cough")


def test_heldout_file_is_in_sync_with_cases():
    sys.path.insert(0, str(ROOT / "hackathon" / "data"))
    from cases import HELDOUT

    stored = [json.loads(line) for line in open(ev.DATA, encoding="utf-8")]
    assert [r["text"] for r in stored] == [case[1] for case in HELDOUT]


def test_second_heldout_file_is_in_sync_and_disjoint_from_the_first():
    sys.path.insert(0, str(ROOT / "hackathon" / "data"))
    from cases import HELDOUT, SEED
    from cases_extra import HELDOUT2

    path = ROOT / "hackathon" / "data" / "heldout2_test.jsonl"
    stored = [json.loads(line) for line in open(path, encoding="utf-8")]
    assert [r["text"] for r in stored] == [case[1] for case in HELDOUT2]
    earlier = {case[1] for case in HELDOUT + SEED}
    assert not earlier & {case[1] for case in HELDOUT2}
