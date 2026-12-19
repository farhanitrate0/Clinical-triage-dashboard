"""Generate targeted training rows with Gemini, then validate them with the repo's rules.

Run from the repository root: python hackathon/gen_gemini.py [rounds]

Why: Adaption's similar-row generation produced mostly English rows and invalid red
flags. This script asks for specific scenarios (every red flag, every language, denials,
resolved symptoms, non-medical text), and keeps a row only if:
- it fits the schema, and the repo's rules give it the level the scenario intended;
- the repo's verification checks raise no issue against the sentence;
- it is not a duplicate, and not close to any held-out or research/data sentence.
Output: hackathon/run/gemini_rows.jsonl (appended; reruns add more rows).
The generated text is synthetic. No real patient data is used.
"""

import csv
import json
import os
import random
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from langchain_core.prompts import ChatPromptTemplate  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from triage.extraction import BASE_URL, DEFAULT_MODEL, SYSTEM_PROMPT  # noqa: E402
from triage.rules import assess  # noqa: E402
from triage.schemas import RedFlag, SymptomExtraction  # noqa: E402
from triage.verify import find_issues  # noqa: E402

RUN = HERE / "run"
OUT = RUN / "gemini_rows.jsonl"
LEVEL_TO_LABEL = {1: "emergency", 2: "emergency", 3: "urgent", 4: "minor", None: "none"}

LANGS = {
    "en": "English",
    "hi": "romanised Hindi mixed with English (Hinglish), written the way people "
    "type on a phone, not Devanagari",
    "fr": "French, including split negations (ne ... pas, ne ... plus) and informal speech",
}
FLAG_DESC = {
    "unresponsive_or_not_breathing": "someone is unconscious, unresponsive or not breathing",
    "active_seizure": "someone is having a seizure or convulsions right now",
    "anaphylaxis": "a severe allergic reaction: swelling of throat or tongue, wheezing, after a sting or food",
    "stroke_signs": "face drooping, slurred speech, or one-sided arm or leg weakness",
    "severe_bleeding": "heavy bleeding that will not stop",
    "poisoning_or_overdose": "swallowed poison, chemicals, or too many pills",
    "self_harm_risk": "the person says they want to die or hurt themselves",
}
# (scenario key, intended label, description, red flags expected or None)
SCENARIOS = [(f"flag:{k}", "emergency", v, k) for k, v in FLAG_DESC.items()] * 3 + [
    (
        "chest",
        "emergency",
        "chest pain, pressure or tightness, or severe trouble breathing, no named red flag",
        None,
    ),
    (
        "denied_emergency",
        "minor_or_none",
        "the person explicitly DENIES an emergency symptom (no chest pain, no trouble breathing, not bleeding) and has only a mild complaint such as a cold, rash or sore throat",
        None,
    ),
    (
        "past_emergency",
        "none",
        "an emergency symptom that happened earlier and is now fully gone; nothing is wrong right now",
        None,
    ),
    (
        "urgent",
        "urgent",
        "a non-emergency problem that needs a doctor soon: vomiting, diarrhea, ear pain, back pain, fever, burning urination, swollen joint, headache. Not a cold, rash or sore throat",
        None,
    ),
    (
        "minor",
        "minor",
        "only minor complaints: cough, sore throat, runny nose, sneezing, congestion, rash or itching",
        None,
    ),
    (
        "none",
        "none",
        "no medical content at all: greeting, microphone test, wrong number, a question about opening hours, thanks",
        None,
    ),
]


class Row(BaseModel):
    text: str
    active_symptoms: list[str]
    negated_symptoms: list[str]
    past_symptoms: list[str]
    red_flags: list[RedFlag]


class Batch(BaseModel):
    rows: list[Row]


PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You write synthetic training data for a symptom-extraction model. "
            "No real patients exist. Each row is a short message a patient or caller "
            "might send, plus its correct extraction.\n\nThe extraction rules the model "
            "must follow:\n" + SYSTEM_PROMPT + "\n\nFindings are short standard "
            "English medical terms, even when the message is not English. red_flags "
            "may only contain values from the allowed list and only when the emergency "
            "is present now. A red flag always comes with at least one active symptom. "
            "Never put a symptom in two lists.",
        ),
        (
            "human",
            "Write {n} different messages in {language}.\nScenario: {scenario}.\n"
            "Make them varied: {style}. Different people, ages, wording and length "
            "(4 to 30 words). Do not copy the example wording; no two messages may "
            "start the same way.\nGive each its extraction.",
        ),
    ]
)
STYLES = [
    "first person, casual, a typo or two",
    "a worried relative describing someone else in third person",
    "terse, no punctuation, like a voice transcript",
    "detailed, two sentences, with timing (since morning, for three days)",
    "panicked and short",
    "polite and formal, like a call to a clinic",
    "mixing a denied symptom with the real problem",
    "slang and regional wording",
]


def normalise(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def jaccard(a: str, b: str) -> float:
    wa, wb = set(a.split()), set(b.split())
    return len(wa & wb) / len(wa | wb) if wa | wb else 0.0


def blocked_sentences() -> list[str]:
    blocked = [
        normalise(json.loads(line)["text"])
        for line in open(HERE / "data" / "heldout_test.jsonl", encoding="utf-8")
    ]
    for path in (ROOT / "research" / "data").glob("*.tsv"):
        with open(path, encoding="utf-8") as file:
            blocked += [
                normalise(r["text"]) for r in csv.DictReader(file, delimiter="\t")
            ]
    return blocked


def accept(row: Row, intended: str, flag: str | None) -> str | None:
    """None if the row is good, else the reason it is not."""
    found = SymptomExtraction(
        active_symptoms=row.active_symptoms,
        negated_symptoms=row.negated_symptoms,
        past_symptoms=row.past_symptoms,
        red_flags=row.red_flags,
    )
    label = LEVEL_TO_LABEL[assess(found).level]
    if intended == "minor_or_none":
        if label not in ("minor", "none"):
            return f"label {label}"
    elif label != intended:
        return f"label {label}"
    if flag and flag not in row.red_flags:
        return "missing flag"
    if not flag and row.red_flags and intended != "emergency":
        return "unexpected flag"
    if row.red_flags and not row.active_symptoms:
        return "flag without active"
    allsyms = [
        s.strip().lower()
        for s in row.active_symptoms + row.negated_symptoms + row.past_symptoms
    ]
    if len(allsyms) != len(set(allsyms)):
        return "symptom in two lists"
    if find_issues(row.text, found):
        return "verification issue"
    if not 3 <= len(row.text) <= 400:
        return "length"
    return None


def main() -> None:
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    key = os.environ["GOOGLE_API_KEY"]
    llm = ChatOpenAI(
        model=os.environ.get("GEMINI_MODEL", DEFAULT_MODEL),
        api_key=key,
        base_url=BASE_URL,
        temperature=1.0,
        timeout=90,
        max_retries=3,
    )
    chain = PROMPT | llm.with_structured_output(Batch, method="function_calling")

    RUN.mkdir(exist_ok=True)
    blocked = blocked_sentences()
    seen: set[str] = set()
    if OUT.exists():
        seen = {
            normalise(json.loads(line)["text"]) for line in open(OUT, encoding="utf-8")
        }
    stats: dict[str, int] = {}
    kept = 0
    rng = random.Random(len(seen))

    for _ in range(rounds):
        for lang, language in LANGS.items():
            for name, intended, scenario, flag in SCENARIOS:
                if os.environ.get("SKIP_EMERGENCY") and intended == "emergency":
                    continue
                style = ", ".join(rng.sample(STYLES, 3))
                try:
                    batch = chain.invoke(
                        {
                            "n": 8,
                            "language": language,
                            "scenario": scenario,
                            "style": style,
                        }
                    )
                except Exception as error:
                    stats[f"call failed: {type(error).__name__}"] = (
                        stats.get(f"call failed: {type(error).__name__}", 0) + 1
                    )
                    time.sleep(10)
                    continue
                for row in batch.rows if batch else []:
                    key_text = normalise(row.text)
                    reason = accept(row, intended, flag)
                    if not reason and key_text in seen:
                        reason = "duplicate"
                    if not reason and any(jaccard(key_text, b) >= 0.7 for b in blocked):
                        reason = "close to held-out/research"
                    if reason:
                        stats[reason] = stats.get(reason, 0) + 1
                        continue
                    seen.add(key_text)
                    kept += 1
                    record = {
                        "lang": lang,
                        "scenario": name,
                        "text": row.text.strip(),
                        "response": SymptomExtraction(
                            active_symptoms=row.active_symptoms,
                            negated_symptoms=row.negated_symptoms,
                            past_symptoms=row.past_symptoms,
                            red_flags=row.red_flags,
                        ).model_dump_json(),
                    }
                    with open(OUT, "a", encoding="utf-8") as file:
                        file.write(json.dumps(record, ensure_ascii=False) + "\n")
                time.sleep(2)
        print(f"round done: kept {kept} so far; dropped {stats}", flush=True)


if __name__ == "__main__":
    for line in (ROOT.parent / "api.env").read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("\"'"))
    main()
