# Clinical Triage Dashboard

[![CI](https://github.com/farhanitrate0/Clinical-triage-dashboard/actions/workflows/ci.yml/badge.svg)](https://github.com/farhanitrate0/Clinical-triage-dashboard/actions/workflows/ci.yml)

A research prototype for explainable symptom triage. A patient's description, typed or spoken, is turned into structured findings by a large language model, and fixed rules map those findings to a suggested urgency level on the Canadian Triage and Acuity Scale (CTAS):

- **Extraction:** Gemini returns current, denied and past symptoms in English, plus emergency red flags.
- **Triage:** Python rules choose the level and report which finding caused it.

The language model never chooses the level. The accuracy of this pipeline has not yet been measured; that is the next research step (see [Roadmap](#roadmap)).

> **Research prototype.** This is not a medical device and has not been clinically validated. Text is sent to Google's Gemini API and audio to Google's speech recognition service, so do not enter real patient information. See [CLINICAL_SAFETY_AUDIT.md](CLINICAL_SAFETY_AUDIT.md).

---

## Demo

**Live demo:** <https://clinical-triage-dashboard.onrender.com>

![The dashboard suggesting CTAS 2 for stroke symptoms](docs/screenshot.png)

### Example outputs

| Input | Current | Denied | Level |
|---|---|---|---|
| I have crushing chest pain | crushing chest pain | | 2 |
| My left arm is completely numb and my face is drooping. | left arm numbness, facial drooping | | 2 |
| I swallowed a whole bottle of sleeping pills | drug overdose | | 2 |
| Mujhe kal se halka bukhar aur khansi hai, chest pain nahi hai. | mild fever, cough | chest pain | 3 |
| J'ai une toux depuis hier, mais pas de fievre. | cough | fever | 4 |

These are single runs that show the behaviour. They are not an evaluation.

---

## Highlights

| | |
|---|---|
| **Traceable decisions** | Every level comes from a rule, and the dashboard shows a processing log of each check |
| **Safe failure** | If the model call fails, the app reports "triage unavailable" and gives no level |
| **Two routes to an emergency** | A model red flag or a keyword match on an extracted symptom is enough to raise the level |
| **Conservative default** | A symptom the rules do not recognise is rated Level 3, not minor |
| **Multilingual input** | Typed Hinglish and French are translated to English findings (not yet evaluated) |
| **Tested rules and failures** | Automated tests for the rules and API errors, run without a model key |

---

## Experiment: local fine-tuned classifier

XLM-RoBERTa was fine-tuned with LoRA to sort symptom sentences into four urgency classes. On 120 English, Hinglish and French test sentences it reached **65% accuracy and 67% emergency recall** (mean of three seeds).

It misses one emergency in three, so the dashboard does not use it. Training and test sentences are synthetic, written by an AI assistant and not by clinicians. Setup, per-language results and the failed first attempt are in [research/](research/README.md).

---

## System Architecture

```mermaid
flowchart LR
    A["Voice recording"] -->|"Google speech to text"| B["Symptom text"]
    B --> C["FastAPI /triage<br/>Pydantic validation"]
    C --> D["Gemini extraction<br/>structured output"]
    D -->|"findings + red flags"| E["CTAS rules"]
    E --> F["Level + reason"]
    D -->|"call fails"| G["Triage unavailable"]
    F --> H["Streamlit dashboard"]
    G --> H
```

Extraction and triage are two steps of a LangGraph pipeline. The API and the interface run in one Docker container, with only the interface exposed.

### Triage rules

| Level | Assigned when |
|---|---|
| 1, Resuscitation | Unresponsive or not breathing, active seizure, anaphylaxis |
| 2, Emergent | Stroke signs, severe bleeding, poisoning or overdose, self-harm risk, chest pain, breathing difficulty, fainting, abdominal pain, or symptoms described as severe or crushing |
| 3, Urgent | Any other current symptom |
| 4, Less urgent | Only minor complaints, such as cough, sore throat or rash |
| No level | No current symptoms identified; a clinician should assess |

Level 5 is never assigned. The full lists are in [triage/rules.py](triage/rules.py).

---

## Repository Structure

| File | Role |
|---|---|
| [app.py](app.py) | Streamlit dashboard |
| [triage/api.py](triage/api.py) | FastAPI endpoints: `/triage`, `/transcribe`, `/health` |
| [triage/pipeline.py](triage/pipeline.py) | LangGraph pipeline: extract, then assess |
| [triage/extraction.py](triage/extraction.py) | Gemini prompt and call |
| [triage/rules.py](triage/rules.py) | CTAS rules |
| [triage/schemas.py](triage/schemas.py) | Pydantic data models |
| [triage/transcription.py](triage/transcription.py) | Speech to text |
| [tests/](tests/) | Rule and API tests |
| [research/](research/) | LoRA fine-tuning experiment and evaluation scripts |
| [Dockerfile](Dockerfile) | Container image |

---

## Getting Started

You need a [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/farhanitrate0/Clinical-triage-dashboard.git
cd Clinical-triage-dashboard
cp .env.example .env          # then add your key
```

**Docker**
```bash
docker build -t triage .
docker run -p 8501:8501 --env-file .env triage
```
Open <http://localhost:8501>.

**Local Python** (3.11)
```bash
pip install -r requirements.txt
uvicorn triage.api:app --port 8000     # terminal 1
streamlit run app.py                   # terminal 2
```

**Tests**
```bash
pip install -r requirements-dev.txt
pytest
```

---

## Tech Stack

- **Backend:** Python, FastAPI, Pydantic, Uvicorn
- **LLM pipeline:** LangGraph, LangChain, Gemini API (OpenAI-compatible endpoint)
- **Speech:** SpeechRecognition with Google's web speech service
- **Frontend:** Streamlit
- **Tooling:** pytest, Ruff, GitHub Actions, Docker, Render

---

## Limitations

- **No evaluation of the live pipeline:** its extraction and triage accuracy have not been measured.
- **Rules are illustrative:** they were not written or reviewed by clinicians and use no vital signs, age or history.
- **Depends on extraction:** both emergency routes read the model's output, so a symptom it misses is missed by both.
- **Past and denied symptoms never raise the level**, even when they would matter clinically.
- **Cloud processing:** patient text and audio leave the machine.
- **Voice input** is transcribed as US English only.

## Roadmap

- [x] Rule-based triage with traceable reasons and safe failure
- [x] Text and voice input, Docker deployment and a hosted demo
- [x] Automated tests and continuous integration
- [x] Proof-of-concept LoRA classifier, evaluated on synthetic English, Hinglish and French sentences
- [ ] Clinician-labelled test set, reporting under-triage rate for the full pipeline
- [ ] Local LLM for extraction, so patient text stays on the machine
- [ ] Local speech recognition (e.g. Whisper) with more languages
- [ ] Clinician review of the rules, with vital signs and age as inputs
- [ ] Human sign-off step before a level is recorded
- [ ] Better training data for the local classifier, compared against the LLM pipeline

---

## Author
**Mohd Farhan Ali**

## License
Released under the [MIT License](LICENSE). For research use only; not a medical device.
