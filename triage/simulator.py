"""Scripted patient arrivals for demonstrating and spot-checking the pipeline.

The cases and their expected levels were written for this prototype, not by
clinicians. Run them all (uses the model): python -m triage.simulator
"""

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class SimulatedPatient:
    id: str
    age: int
    sex: str
    language: str
    text: str
    expected_level: int | None


PATIENTS = (
    SimulatedPatient(
        "SIM-001",
        58,
        "M",
        "English",
        "I have crushing chest pain going into my jaw.",
        2,
    ),
    SimulatedPatient(
        "SIM-002",
        67,
        "F",
        "English",
        "My face is drooping on one side and my speech is slurred.",
        2,
    ),
    SimulatedPatient(
        "SIM-003", 3, "M", "Hinglish", "Bachche ne galti se phenyl pee liya.", 2
    ),
    SimulatedPatient(
        "SIM-004",
        24,
        "F",
        "English",
        "A bee stung me and now my throat is swelling and I cannot breathe.",
        1,
    ),
    SimulatedPatient(
        "SIM-005",
        40,
        "M",
        "English",
        "He is having a seizure right now and is not responding.",
        1,
    ),
    SimulatedPatient(
        "SIM-006", 31, "F", "Hinglish", "Do din se bukhar aur ulti ho rahi hai.", 3
    ),
    SimulatedPatient(
        "SIM-007", 45, "M", "French", "J'ai mal à l'oreille depuis mardi.", 3
    ),
    SimulatedPatient("SIM-008", 29, "F", "English", "It burns every time I pee.", 3),
    SimulatedPatient(
        "SIM-009", 22, "M", "Hinglish", "Halki khansi hai aur naak beh rahi hai.", 4
    ),
    SimulatedPatient(
        "SIM-010", 35, "F", "French", "J'ai une petite toux, pas de fièvre.", 4
    ),
    SimulatedPatient(
        "SIM-011",
        50,
        "M",
        "English",
        "I need a refill of my blood pressure tablets.",
        None,
    ),
    SimulatedPatient(
        "SIM-012",
        62,
        "M",
        "English",
        "I had chest pain last year but I am completely fine now.",
        None,
    ),
)


def random_patient(previous_id: str | None = None) -> SimulatedPatient:
    """A random arrival, never the same patient twice in a row."""
    return random.choice([p for p in PATIENTS if p.id != previous_id])


def main() -> None:
    from dotenv import load_dotenv

    from triage.extraction import ExtractionError
    from triage.pipeline import run_triage

    load_dotenv()
    matched = completed = 0
    for patient in PATIENTS:
        try:
            result = run_triage(patient.text)
        except ExtractionError:
            print(f"{patient.id}: triage unavailable")
            continue
        completed += 1
        matched += result.level == patient.expected_level
        print(
            f"{patient.id} ({patient.language}): expected {patient.expected_level}, "
            f"got {result.level} after {result.attempts} attempt(s)"
        )
    print(f"{matched} of {completed} completed cases matched")


if __name__ == "__main__":
    main()
