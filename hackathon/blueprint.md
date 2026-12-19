# Adaption: what to paste where

Field names in Adaption's UI may differ from the ones below. The content is what matters.
Files referenced are in `hackathon/data/`.

## 0. Rules for the whole project

- Synthetic data only. Never type or upload anything from a real patient.
- Do **not** upload `heldout_test.jsonl` or anything in `research/data/test.tsv`.
  They are the exam. If the model sees them, the numbers mean nothing.
- Keep a note of every run (date, settings, credits used). The model card needs it.

## 1. Seed examples

Upload `seed_train.csv` (columns: `text`, `lang`, `response`). 48 hand-written
examples, 16 per language (English, Hinglish, French). `response` is the exact JSON
the model must output. Use them as the examples for Invent a Dataset, and/or as the
starting dataset for Blueprint and Expand.

## 2. Invent a Dataset: behaviour description

Paste this as the description of the behaviour the model should learn:

> The model reads one short message from a patient or a caller, written in English,
> romanised Hindi (Hinglish) or French, and returns one JSON object with four lists:
> `active_symptoms` (what the person has right now), `negated_symptoms` (what they
> explicitly deny), `past_symptoms` (what has resolved or is no longer active) and
> `red_flags` (only emergencies present right now). Findings are short standard
> English medical terms whatever the input language. Red flags are limited to:
> unresponsive_or_not_breathing, active_seizure, anaphylaxis, stroke_signs,
> severe_bleeding, poisoning_or_overdose, self_harm_risk. The model never diagnoses,
> never infers a symptom that was not described, and returns four empty lists for
> greetings, microphone tests, wrong numbers and other non-medical text.

Ask for a spread that matches how people really write, not templates:

- Slang, typos, missing punctuation, voice-transcription errors, run-on sentences.
- Hinglish with mixed Hindi and English words; French with split negations
  ("ne ... pas", "ne ... plus") and double negatives.
- Third person ("my father", "the baby", "mon voisin") as well as first person.
- Denials next to a symptom ("no fever, but ..."), and resolved symptoms
  ("I had X yesterday, it's gone").
- A mix of emergencies, urgent and minor complaints, and non-medical text. Aim for
  roughly 30% emergencies, 30% urgent, 25% minor, 15% no symptoms.
- Every emergency type in the red-flag list, each in all three languages.
- Hard negatives: the word for an emergency without the emergency ("I don't have
  chest pain", "my chest pain went away yesterday", "the blood test was fine").
- At least 1,500 rows if credits allow. Fewer, cleaner rows beat many noisy ones.

## 3. Blueprint: tone, safety and policy rules

- Output is always a single valid JSON object with exactly the four keys. No prose,
  no markdown, no extra keys.
- `red_flags` only from the seven allowed values.
- A symptom is never in two lists. A denied emergency is **not** a red flag.
- Do not infer a symptom, a diagnosis, an age, or a cause that the text does not say.
- When unsure whether an emergency is present, keep it as an active symptom in plain
  words (for example "chest pain") rather than dropping it. A missed emergency is
  the costly mistake.
- Never include real names, phone numbers, addresses or other identifying details.
- No medical advice, no reassurance, no instructions in the output.

## 4. Expand

Expand the dataset to more languages and localisations if credits allow. Suggested
order: Hindi in Devanagari script, Spanish, Arabic, Bengali. If you add a language, add
15 or more held-out sentences for it to `cases.py` (by hand, not generated), rebuild with
`build_data.py`, and report it separately. Do not report a language you did not test.

## 5. Quality check before training

Open the dataset and look at it:

- Sample 50 rows by hand. Is every `response` right? Fix or drop wrong rows.
- Check no row equals a held-out sentence (copy a few held-out sentences into the
  search box). `build_data.py` already guarantees this for the seed file only.
- Check the class mix, the language mix, and the length spread.

## 6. Visualize: questions to ask (screenshot the answers for the write-up)

- Which red flags are rarest in the dataset, and in which languages?
- Show rows where a symptom is both denied and an emergency word appears.
- Which rows have empty lists, and are they all really non-medical?
- Show rows with the longest inputs. Do they follow the output rules?
- After training: which held-out cases did the model get wrong, and what do they have
  in common? (Upload the `misses` list from `eval_<name>.json` as a separate
  dataset, not into training data.)

## 7. AutoScientist: the goal

> Maximise recall of emergency red flags and valid JSON output on English, Hinglish
> and French patient messages, without adding symptoms that were not described.
> Under-triage (calling an emergency less urgent) is the worst error.

Base model: pick a small open model that Adaption can export (the 1B to 8B range).
Choose one with decent Hindi and French, and with a licence that allows release. Record
the licence name in the model card.

## 8. Export

Export the weights. For the eval, the model needs to be served through an
OpenAI-compatible endpoint (see RUNBOOK.md). Release the weights to Hugging Face and
Kaggle.
