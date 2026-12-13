# Clinical Triage Dashboard

[![CI](https://github.com/farhanitrate0/Clinical-triage-dashboard/actions/workflows/ci.yml/badge.svg)](https://github.com/farhanitrate0/Clinical-triage-dashboard/actions/workflows/ci.yml)

A research prototype that turns a patient's description of symptoms, typed or spoken, into a suggested urgency level on the Canadian Triage and Acuity Scale (CTAS).

**Live demo:** https://clinical-triage-dashboard.onrender.com

> **Not a medical device.** It has not been clinically validated and must not be used for real triage. Text is sent to Google's Gemini API and audio to Google's speech recognition service, so do not enter real patient information.

![The dashboard suggesting CTAS 2 for stroke symptoms](docs/screenshot.png)

## Design

The language model reads the text. It does not choose the level: fixed rules in Python do, so every result can be traced to a finding.

```mermaid
flowchart LR
    V[Voice recording] -->|speech to text| T[Symptom text]
    T --> E[Gemini extraction]
    E -->|current, denied, past, red flags| R[CTAS rules]
    R --> D[Suggested level and reason]
    E -->|call fails| U[Triage unavailable]
```

- **Extraction.** Gemini returns current, denied and past symptoms in English, plus any emergency red flags. The prompt covers Hinglish, French negations and double negatives.
- **Two checks for emergencies.** A red flag from the model or a keyword match on a current symptom is enough to raise the level.
- **Safe failure.** If the model call fails, the app says triage is unavailable and gives no level.

## Triage rules

| Level | Assigned when |
|---|---|
| 1, Resuscitation | Unresponsive or not breathing, active seizure, anaphylaxis |
| 2, Emergent | Stroke signs, severe bleeding, poisoning or overdose, self-harm risk, chest pain, breathing difficulty, fainting, abdominal pain, or symptoms described as severe or crushing |
| 3, Urgent | Any other current symptom |
| 4, Less urgent | Only minor complaints, such as cough, sore throat or rash |
| No level | No current symptoms identified; a clinician should assess |

Level 5 is never assigned. The full lists are in [`triage/rules.py`](triage/rules.py).

## Run locally

Needs Python 3.11 and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/farhanitrate0/Clinical-triage-dashboard.git
cd Clinical-triage-dashboard
pip install -r requirements.txt
cp .env.example .env          # then add your key

uvicorn triage.api:app --port 8000     # terminal 1
streamlit run app.py                   # terminal 2
```

Or with Docker:

```bash
docker build -t triage .
docker run -p 8501:8501 --env-file .env triage
```

## API

| Endpoint | Input | Returns |
|---|---|---|
| `POST /triage` | `{"text": "..."}` | Level, reason and findings; `503` if the model is unavailable |
| `POST /transcribe` | WAV file | Transcript |
| `GET /health` | | Service status |

## Tests

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

The tests cover the rules and the API's failure handling. They replace the model, so they need no key.

## Project structure

```
app.py               Streamlit interface
triage/
  api.py             FastAPI endpoints
  pipeline.py        LangGraph pipeline: extract, then assess
  extraction.py      Gemini prompt and call
  rules.py           CTAS rules
  schemas.py         Data models
  transcription.py   Speech to text
tests/               Rule and API tests
```

## Limitations

- **The rules are illustrative.** They were not written or reviewed by clinicians and use no vital signs, age or medical history.
- **Accuracy is unmeasured.** There is no labelled evaluation of extraction or triage.
- **Past and denied symptoms do not raise the level**, even when they would matter clinically.
- **Voice input is English (US) only.**

## Next steps

1. Build a labelled test set in English, Hinglish and French, and report the under-triage rate.
2. Have a clinician review the rules.
3. Add vital signs and age to the assessment.
