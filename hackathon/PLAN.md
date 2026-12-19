# Adaptive Intelligence Challenge: work plan

**Idea:** replace the Gemini extraction step of this triage app with a small open
model trained on Adaption. The CTAS rules (`triage/rules.py`) and the verification
loop stay unchanged, so the model only has to do one job: patient text (English,
Hinglish, French) to `SymptomExtraction` JSON.

**Headline claim to test (not assume):** a small open model gets close to Gemini on
extraction and red-flag recall, runs locally, and sends no patient text to a third party.

## What the assistant does (offline, in this clone)

1. [x] Read the repo: schema, prompt, rules, verification, research data, safety audit.
2. [x] `hackathon/data/cases.py`: hand-written gold cases, seed set and a separate
   held-out set, three languages, with denials, past symptoms, non-medical text.
3. [x] `hackathon/data/build_data.py`: validates every case against the schema and
   the rules, checks the held-out set shares no sentence with any training data
   (including `research/data/`), and writes JSONL (chat format) and CSV for upload.
4. [x] `hackathon/blueprint.md`: the Invent-a-Dataset description, Blueprint rules,
   Expand languages and the AutoScientist goal, ready to paste.
5. [x] `triage/extraction.py`: `TRIAGE_BACKEND=gemini|local` switch. Local talks to any
   OpenAI-compatible server (Ollama, vLLM, llama.cpp). Default stays Gemini.
6. [x] Tests for the local backend, and the existing suite still passes.
7. [x] `hackathon/eval/eval_extraction.py`: one script that scores any backend on the
   held-out set: JSON validity, emergency recall, under-triage, level accuracy,
   active-symptom F1. Plus a comparison table builder.
8. [x] `hackathon/MODEL_CARD.md`, `hackathon/SUBMISSION.md`, `hackathon/upload.py`
   (Hugging Face push), and a README/safety-audit section for the local backend.
9. [x] `hackathon/RUNBOOK.md`: the exact steps only the user can do (Adaption signup,
   dataset generation, AutoScientist run, running the eval, uploading, submitting).

## What the assistant cannot do (needs the user)

- Sign in to Adaption, spend credits, run Forge/Invent/AutoScientist/Visualize.
- Download or serve the trained model, run the final eval numbers.
- Create the Hugging Face / Kaggle repos and submit on HackCulture.
- Confirm with HackCulture that pre-existing code is acceptable.

No result numbers are written anywhere in advance. The model card has blanks that the
eval script fills in.
