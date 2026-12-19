"""Build heldout3_test.jsonl: 41 messages typed by a human (the author), not an LLM.

The sentences were written by the author in the sentence collector page
(hackathon/collect/sentence_collector.html) on 19 Dec 2026, without labels. The gold
findings below were then written by the AI assistant before any model was run on
them; the level comes from the repository's rules applied to those findings.
Run from the repository root:

    python hackathon/data/build_heldout3.py
"""

import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

from triage.rules import assess  # noqa: E402
from triage.schemas import SymptomExtraction  # noqa: E402

SOURCE = ROOT / "hackathon" / "run" / "review" / "my_sentences_2026-12-19.jsonl"
OUT = HERE / "heldout3_test.jsonl"
LEVEL = {1: "emergency", 2: "emergency", 3: "urgent", 4: "minor", None: "none"}


def g(active=(), negated=(), past=(), flags=()):
    return {
        "active_symptoms": list(active),
        "negated_symptoms": list(negated),
        "past_symptoms": list(past),
        "red_flags": list(flags),
    }


# One entry per line of SOURCE, in order. Comments give the reading.
GOLD = [
    g(["diarrhea", "crying"]),  # child diarrhoea since morning, crying
    g(["fall from stairs", "pregnancy"]),  # pregnant, fell on the stairs
    g(["back pain"]),  # spine pain since morning
    g(["suicidal ideation"], flags=["self_harm_risk"]),  # lost the will to live
    g(past=["fever"]),  # fever yesterday, fine now
    g(
        ["abdominal pain", "wrong medication taken"]
    ),  # took wrong medicine, stomach pain
    g(["urinary urgency"]),  # odd feeling, like needing to pee
    g(["ear swelling", "allergic reaction"]),  # ate peanuts, ears swelling
    g(),  # wants to lose weight
    g(["ear bleeding", "fall"]),  # blood from the ear after a fall
    g(["sore throat"]),  # throat hoarse after ice cream
    g(["runny nose", "chills"]),  # cold and chills for 3 days
    g(["diarrhea"]),  # diarrhoea after spicy food
    g(past=["cough", "runny nose"]),  # cough and cold have stopped
    g(["medication overdose", "dizziness"], flags=["poisoning_or_overdose"]),
    g(["poisoning", "fainting"], flags=["poisoning_or_overdose"]),  # rat poison
    g(),  # chewing gum stuck in hair
    g(["high blood pressure"]),  # BP high after sweets and tea
    g(["shortness of breath", "chest heaviness"]),  # breathless, heavy feeling
    g(["itching"]),  # ate cashews, itching since
    g(["dizziness", "diabetes"]),  # diabetic, head spinning
    g(["dog bite"]),  # bitten by own pet dog
    g(["eye itching", "eye swelling"]),  # itchy eye now swollen for days
    g(["severe chest pain"]),  # very strong chest pain
    g(["fainting"]),  # friend ate something and fell down
    g(["unconscious"], flags=["unresponsive_or_not_breathing"]),  # not waking up
    g(past=["abdominal pain"]),  # took stomach-ache medicine yesterday
    g(["fall from stairs"]),  # elderly parents fell on the stairs
    g(["insomnia", "restlessness"]),  # cannot sleep for days, restless
    g(["palpitations"]),  # heart beating very fast
    g(
        ["difficulty breathing", "fall"]
    ),  # fell while running, could not breathe, asthma
    g(["chemical burn"]),  # hand in acid, burned
    g(["ear swelling"]),  # odd swelling on the ears from flowers
    g(["itching"]),  # itching, strong urge to scratch
    g(["ear pain", "tinnitus"]),  # ear pain and strange sound
    g(["dizziness", "fainting"]),  # dizzy from heat, fell on the road
    g(["excessive thirst", "vomiting"]),  # very thirsty, vomited 3 times
    g(["bone fracture"]),  # broke a bone playing
    g(),  # "im good today"
    g(["mild dizziness"]),  # slightly dizzy
    g(["toothache"]),  # cavity pain
]


def tokens(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"\w+", text.lower()))


def main() -> None:
    with open(SOURCE, encoding="utf-8") as f:
        texts = [json.loads(x)["text"] for x in f if x.strip()]
    assert len(texts) == len(GOLD), (len(texts), len(GOLD))

    with open(ROOT / "hackathon" / "run" / "train_v3.csv", encoding="utf-8") as f:
        train = [tokens(r["text"]) for r in csv.DictReader(f)]

    counts: dict[str, int] = {}
    with open(OUT, "w", encoding="utf-8") as out:
        for text, gold in zip(texts, GOLD, strict=True):
            t = tokens(text)
            near = max(len(t & s) / len(t | s) for s in train if t | s)
            if near >= 0.7:
                print(f"near-duplicate of a training row ({near:.2f}): {text}")
            label = LEVEL[assess(SymptomExtraction.model_validate(gold)).level]
            counts[label] = counts.get(label, 0) + 1
            row = {"lang": "hi", "text": text, "label": label, "gold": gold}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{label:9} {text}")
    print(len(texts), "rows", counts, "->", OUT)


if __name__ == "__main__":
    main()
