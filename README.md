# Clinical Triage Dashboard

[![CI](https://github.com/farhanitrate0/Clinical-triage-dashboard/actions/workflows/ci.yml/badge.svg)](https://github.com/farhanitrate0/Clinical-triage-dashboard/actions/workflows/ci.yml)

A research prototype for explainable symptom triage. A patient's description, typed or spoken, is turned into structured findings by a large language model, and fixed rules map those findings to a suggested urgency level on the Canadian Triage and Acuity Scale (CTAS):

- **Extraction:** Gemini returns current, denied and past symptoms in English, plus emergency red flags.
- **Triage:** Python rules choose the level and report which finding caused it.

The language model never chooses the level. It has been tested only on synthetic sentences (see [Evaluation](#evaluation)); testing on independently written data is the next research step (see [Future research](#future-research)).

> **Research prototype.** This is not a medical device and has not been clinically validated. Text is sent to Google's Gemini API and audio to Google's speech recognition service, so do not enter real patient information. See [CLINICAL_SAFETY_AUDIT.md](CLINICAL_SAFETY_AUDIT.md).

## Experiment: an open model for the extraction step (Adaptive Intelligence Challenge)

The app currently uses Gemini for extraction. For the Adaption Adaptive Intelligence Challenge (December 2026) I tested whether a small open model could do this step instead, so patient text could stay on the device. I trained Qwen3.5-2B with Adaption's Invent a Dataset, Expand, AutoScientist and Visualize. Gemini remains the default; the app may move to the open model if it proves better on real messages, which it does not yet.

| | Accuracy | Emergency recall | Over-triage |
|---|---|---|---|
| Qwen3.5-2B, untuned | 62.2% | 43.5% | 14.4% |
| **Qwen3.5-2B + LoRA (v4)** | **95.6%** | **95.7%** (66/69) | **2.8%** |
| Gemini 3.1 Flash-Lite | 89.4% | 98.6% (68/69) | 10.0% |

180 held-out synthetic sentences in English, Hinglish and French; v4 vs Gemini accuracy McNemar p = 0.027. On 41 real WhatsApp-style Hinglish messages the model is weaker (61% vs Gemini's 85%); see the model card for every error and limit.

- **Model:** [Hugging Face](https://huggingface.co/Farhanitrate0/triage-extractor-qwen3.5-2b-lora) · [Kaggle](https://www.kaggle.com/models/mohdfarhanali/triage-extractor-qwen3-5-2b-lora)
- **Model card, data, eval and stats scripts:** [hackathon/](hackathon/MODEL_CARD.md)

![Results](hackathon/figures/results.png)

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
| **Self-checking** | Findings that do not match the patient's text are sent back to the model with the problem described |
| **Safe failure** | If the model call fails, the app reports "triage unavailable" and gives no level |
| **Two routes to an emergency** | A model red flag or a keyword match on an extracted symptom is enough to raise the level |
| **Conservative default** | A symptom the rules do not recognise is rated Level 3, not minor |
| **Multilingual input** | Typed Hinglish and French are translated to English findings (tested on synthetic sentences only) |
| **Tested rules and failures** | Automated tests for the rules and API errors, run without a model key |

---

## Evaluation

Both approaches were run on the same 120 test sentences (40 each in English, Hinglish and French):

| | Accuracy | Emergency recall | Under-triage rate |
|---|---|---|---|
| Gemini extraction + rules (`gemini-3.1-flash-lite`, one run) | 90.0% | 100% | 0.0% |
| Fine-tuned XLM-RoBERTa with LoRA (mean of three seeds) | 65.0% | 66.7% | 10.6% |

All 12 errors of the Gemini pipeline rated a sentence as more urgent than labelled, mostly minor complaints rated Level 3.

**These numbers are optimistic.** The sentences are synthetic, written by an AI assistant and not by clinicians. The same assistant wrote the rules and the verification checks, and the labels follow the rules' own definitions. They show that the pipeline behaves as designed on this set, not how it would perform on patients.

The dashboard uses the Gemini pipeline. The classifier's setup, per-language results and failed first attempt are in [research/](research/README.md).

---
## System Architecture

```mermaid
flowchart TD
    A["Voice, text or simulated patient"] --> B["FastAPI /triage-stream<br/>Pydantic validation"]
    B --> C["Extract<br/>Gemini, structured output"]
    C --> V{"Verify<br/>findings match the text?"}
    V -->|"no, up to 2 retries with feedback"| C
    V -->|"yes, or retries used up"| R["Assess<br/>CTAS rules"]
    R -->|"level 1-2"| E["Emergency care"]
    R -->|"level 3-4"| S["Standard queue"]
    R -->|"no level"| H["Clinician review"]
    C -->|"model call fails"| X["Triage unavailable"]
```

The pipeline is a LangGraph state machine with one cycle. Each step is streamed to the dashboard as it finishes. The API and the interface run in one Docker container, with only the interface exposed.

### Verification loop

The checks in [triage/verify.py](triage/verify.py) are deterministic. They flag a topic in the patient's words (stroke signs, chest, breathing, bleeding, seizure, consciousness, poisoning, self-harm) that no finding covers, a symptom listed as both current and denied, or a red flag with no current symptom. If problems remain after two retries, a level 1 or 2 result stands with a warning, and anything lower is withheld for a clinician.

### Patient simulation

"Simulate patient arrival" loads one of 12 scripted patients in English, Hinglish or French and compares the result with the level expected for that case. `python -m triage.simulator` runs them all. The cases were written for this prototype, not by clinicians.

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
| [triage/api.py](triage/api.py) | FastAPI endpoints: `/triage`, `/triage-stream`, `/transcribe`, `/health` |
| [triage/pipeline.py](triage/pipeline.py) | LangGraph state machine: extract, verify, assess, route |
| [triage/verify.py](triage/verify.py) | Checks that send extraction back for a retry |
| [triage/simulator.py](triage/simulator.py) | Scripted patient arrivals |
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

**Local model instead of Gemini** (optional, added for the Adaption Adaptive Intelligence Challenge)

Set `TRIAGE_BACKEND=local` to send the extraction step to any OpenAI-compatible server
(Ollama, vLLM, llama.cpp) instead of Gemini, so patient text stays on your machine. Voice
input still uses Google's speech service.

```bash
export TRIAGE_BACKEND=local
export LOCAL_MODEL=<model name on your server>
export LOCAL_BASE_URL=http://localhost:11434/v1   # default: Ollama
```

The challenge model, its results and how to serve it are in [hackathon/MODEL_CARD.md](hackathon/MODEL_CARD.md).

---

## Tech Stack

- **Backend:** Python, FastAPI, Pydantic, Uvicorn
- **LLM pipeline:** LangGraph, LangChain, Gemini API (OpenAI-compatible endpoint)
- **Speech:** SpeechRecognition with Google's web speech service
- **Frontend:** Streamlit
- **Tooling:** pytest, Ruff, GitHub Actions, Docker, Render

---

## Limitations

- **Weak evaluation:** only 120 synthetic sentences, and none written or labelled by clinicians.
- **Rules are illustrative:** they were not written or reviewed by clinicians and use no vital signs, age or history.
- **Depends on extraction:** both emergency routes read the model's output, so a symptom it misses is missed by both.
- **Past and denied symptoms never raise the level**, even when they would matter clinically.
- **Cloud processing:** patient text and audio leave the machine.
- **Voice input** is transcribed as US English only.

## Future research

**Main question:** how often does LLM-plus-rules triage rate a patient as less urgent than they are, especially for Hinglish and French input, and how close can a local model get?

| Direction | What it would test | Status |
|---|---|---|
| Independent test set | Whether results hold on sentences written and labelled by people who have not seen the rules | Next |
| Local LLM extraction | Accuracy against the hosted model, with patient text staying on the machine | Planned |
| Value of the verification loop | Under-triage with and without the retry step | Planned |
| Better local classifier | Whether more varied training data closes the gap to the LLM pipeline | Planned |
| Local speech recognition (e.g. Whisper) | Spoken Hinglish and French, without a cloud service | Exploring |
| Clinical inputs | Clinician review of the rules, adding vital signs and age | Exploring |
| Human sign-off | A clinician confirms or overrides a level before it is recorded | Exploring |

## Roadmap

- [x] Rule-based triage with traceable reasons and safe failure
- [x] Verification loop, streamed steps and patient simulation
- [x] Text and voice input, Docker deployment and a hosted demo
- [x] Automated tests and continuous integration
- [x] Proof-of-concept LoRA classifier and a first evaluation on synthetic sentences
- [ ] Independent, clinician-labelled test set
- [ ] Local LLM and local speech recognition
- [ ] Clinician-reviewed rules with vital signs and human sign-off

---
## Author
**Mohd Farhan Ali**

## License
Released under the [MIT License](LICENSE). For research use only; not a medical device.

## References
- Bullard, M. J. et al. *Revisions to the Canadian Emergency Department Triage and Acuity Scale (CTAS) Guidelines 2016.* CJEM, 2017.
- Conneau, A. et al. *Unsupervised Cross-lingual Representation Learning at Scale.* ACL, 2020.
- Hu, E. J. et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR, 2022.

The rules in this project are a simplification and do not implement the CTAS guidelines.
