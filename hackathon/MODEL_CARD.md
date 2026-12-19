---
license: apache-2.0
language:
  - en
  - hi
  - fr
base_model: Qwen/Qwen3.5-2B
library_name: peft
pipeline_tag: text-generation
tags:
  - lora
  - medical
  - triage
  - information-extraction
  - multilingual
  - hinglish
  - adaption
---

# triage-extractor-qwen3.5-2b-lora: symptom extraction for explainable triage

A LoRA adapter for Qwen3.5-2B (a small open model) that reads a short patient message in
English, romanised Hindi (Hinglish) or French and returns structured findings as JSON. It
is the extraction step of
[Clinical-triage-dashboard](https://github.com/farhanitrate0/Clinical-triage-dashboard),
where it can replace a hosted Gemini API call. Fixed, readable rules then suggest a CTAS
level; the model never chooses the level.

> **Research prototype. Not a medical device. Not clinically validated.**
> Trained and tested on synthetic text only. Do not use it with real patients or for
> any clinical decision. Output must be reviewed by a qualified clinician.

## Results at a glance

Pooled held-out test (180 hand-written sentences, 69 emergencies, never trained on).
95% intervals in brackets (Wilson for rates, Clopper-Pearson for emergency recall).

| System | Accuracy | Emergency recall | Under-triage | Over-triage | Error cost per 100 msgs* |
|---|---|---|---|---|---|
| Qwen3.5-2B, untuned (baseline) | 62.2% [55.0-69.0] | 43.5% (30/69) [31.6-56.0] | 23.3% | 14.4% | 111.1 |
| **This model (v4)** | **95.6% [91.5-97.7]** | **95.7% (66/69) [87.8-99.1]** | **1.7%** | **2.8%** | **4.4** |
| v3 (less Hinglish data) | 93.9% [89.4-96.6] | 95.7% (66/69) | 2.8% | 3.3% | 6.1 |
| v2 (first working release) | 92.2% [87.4-95.3] | 95.7% (66/69) | 2.2% | 5.6% | 7.8 |
| Qwen3.5-4B, same data as v2, run in 4-bit | 89.4% [84.1-93.1] | 87.0% (60/69) | 6.1% | 4.4% | 39.4 |
| Gemini 3.1 Flash-Lite (hosted API, reference) | 89.4% [84.1-93.1] | 98.6% (68/69) [92.2-100] | 0.6% | 10.0% | 10.6 |

\*Error cost weights a miss by how far below the true level it falls (1 level = 1,
2 levels = 3, 3 levels = 9) and an over-call by 1 per level, because a missed
emergency is far worse than an unneeded escalation.

**On real human-typed Hinglish the gap is much larger** (set 3: 41 messages typed on a
phone by the author, 10 emergencies; details under Evaluation):

| System | Accuracy | Emergencies caught | Under-triage |
|---|---|---|---|
| Untuned Qwen3.5-2B | 56.1% | 5/10 | 29.3% |
| v3 | 53.7% | 6/10 | 14.6% |
| **This model (v4)** | **61.0%** | 6/10 | **12.2%** |
| Gemini 3.1 Flash-Lite | 85.4% | 9/10 | 4.9% |

v3 failed on real phone-typed Hinglish. Visualize showed why: only 10% of the training
Hinglish used phone spellings, against 85% of real messages (see "Data analysis with
Visualize"). v4 adds 1,106 WhatsApp-style Hinglish rows from a second Invent spec and
improves on real Hinglish (53.7% to 61.0%), but **Gemini is still far ahead on real
messages**. v4's data spec was written after seeing v3's set-3 failures (it contains none
of the test sentences), so set 3 is not a fully untouched test for v4.

![Results](figures/results.png)

Paired tests on the same 180 sentences (exact McNemar on correct/incorrect):

- v4 vs untuned base: v4 right and base wrong on 61, the reverse on 1, p < 0.001.
  Accuracy gain +33.3 points (95% bootstrap +26.7 to +40.6).
- **v4 vs Gemini: 16 vs 5, p = 0.027.** Accuracy gap +6.1 points (bootstrap +1.1 to
  +11.1): v4 is more accurate than Gemini on these sentences. Gemini still misses fewer
  emergencies (1 vs 3), so on the emergency number Gemini is ahead.
- v4 vs v3: 5 vs 2, p = 0.45; v4 vs v2: 8 vs 2, p = 0.11; v4 vs 4B: 15 vs 4, p = 0.019.

The honest claim: a 2B model that runs on a laptop GPU and sends no patient text to a
third party is more accurate than a hosted API on AI-written English, Hinglish and French
test sentences (95.6% vs 89.4%, p = 0.027) with a quarter of its over-triage, while
missing 2 more emergencies out of 69, and it is clearly worse than that API on real
human-typed Hinglish. Reproduce every number above with
`python hackathon/eval/stats.py tuned-v4` (reads the cached answers; no model calls).

## Task

Input: one message, up to about 2,000 characters.

Output: one JSON object.

```json
{"active_symptoms": ["severe chest pain", "shortness of breath"],
 "negated_symptoms": [],
 "past_symptoms": [],
 "red_flags": []}
```

`red_flags` may only contain: `unresponsive_or_not_breathing`, `active_seizure`,
`anaphylaxis`, `stroke_signs`, `severe_bleeding`, `poisoning_or_overdose`,
`self_harm_risk`. Findings are short English medical terms whatever the input language.
Greetings and other non-medical text give four empty lists.

The adapter was trained on the **bare message with no system prompt**. Send only the
patient text as the user turn (greedy decoding). Adding a long instruction prompt is
outside what it was trained on.

## How to load it

The adapter is for text only. Load it on the plain causal-LM class:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-2B", dtype="bfloat16")
model = PeftModel.from_pretrained(base, "<this repo>")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B")
msgs = [{"role": "user", "content": "Seene mein tez dard hai aur saans phool rahi hai"}]
inputs = tok.apply_chat_template(
    msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True
)
out = model.generate(**inputs, max_new_tokens=200, do_sample=False)
n = inputs["input_ids"].shape[1]
print(tok.decode(out[0][n:], skip_special_tokens=True))
```

**Weight-name warning.** The file Adaption exports names its weights
`...model.language_model.layers...` (the multimodal layout). `AutoModelForCausalLM`
names them `...model.layers...`, and PEFT then skips every adapter weight with only a
warning, so you silently get the *untuned* model. The `adapter_model.safetensors` at
the root of this repo is the same weights with the prefix renamed for the text-only
load above. The untouched export is in `as_exported/` (use it with
`AutoModelForImageTextToText`). Check that no "missing adapter keys" warning appears.
The earlier v3 adapter is kept in `v3/` for comparison.

## How it was made: what each Adaption tool did

Built for the Adaption Adaptive Intelligence Challenge (Dec 2026). Credits used for the
whole project: 300 (balance 1,230 to 930).

| Adaption tool | What it did here | Outcome | Used in v4? |
|---|---|---|---|
| Adaptive Data: Expand (augment) | Grew 48 hand-written seeds to 2,048 rows | 1,011 had invalid red flags, 96% English; 618 passed the filter | Yes (618 rows) |
| Adaptive Data: **Invent a Dataset** | Built 1,000 new rows from a written behaviour spec (`hackathon/invent_prompt.txt`): 50% Hinglish, 25% English, 25% French, messy phone-typed text, hard negatives, exact JSON rules. Dataset `9b603c5f-11e2-4705-ac91-f42ee2081675` | 932 passed validation (93%), 923 kept after removing near-duplicates of the test sets and of existing rows | **Yes (923 rows)** |
| Adaptive Data: **Invent a Dataset**, second spec (after Visualize) | 1,200 WhatsApp-style Hinglish rows (`hackathon/invent_prompt_sms.txt`): short spellings, everyday Hindi body and symptom words, chest, fainting, overdose and self-harm wording. Dataset `c486a71e-ad89-4b4d-98be-9aa8f23809bb` | 1,109 passed validation (92%), 1,106 kept | **Yes (1,106 rows)** |
| Adaptive Data: Adapt with **Blueprint** rules | Rewrote the 3,944 v2 completions under written safety and format rules (`hackathon/blueprint_rules.txt`), instruction mode. Dataset `125730dd-0a79-4f98-9d9b-bc205f995c14` | Changed the triage level on 129 of 3,925 rows (3.3%). Some were fixes ("scratchy throat, no congestion" to minor), some were unsafe ("wheezing quite badly" from emergency to urgent) | No: mixed effect on safety, not used blind |
| Adaptive Data: Adapt, **preference pairs** | Generated chosen/rejected pairs for DPO. Dataset `88a8b0c6-c2bb-4777-9200-86e921d1ab51` | 3,469 pairs; 3,063 differ only in wording or layout, 349 rejected sides are invalid JSON, only 29 rejected sides under-triage | No: too little safety signal for a DPO run |
| **AutoScientist** | Five training runs (below) | v1 failed; v2, v3, v4 work; 4B comparison | Yes |
| **Visualize** | Five questions on the v3 training set (below) | Found why v3 failed on real Hinglish | Led to the second Invent spec and v4 |

**AutoScientist runs.**

| Run | Base | Data | Recipe | Result (pooled held-out) |
|---|---|---|---|---|
| v1 | Qwen3.5-2B | 3,944 rows | AutoScientist's own pick: lr 1e-5, 1 epoch | 100% invalid output on dev; not usable |
| v2 `615260ff-d826-446b-8206-a7201698a113` | Qwen3.5-2B | 3,944 rows | LoRA r16, alpha 32, 3 epochs, lr 2e-4, batch 8, cosine, loss on completion only | 92.2% accuracy, 95.7% emergency recall |
| 4B `cb39c857-4d68-4513-af9e-155f4e1d3910` | Qwen3.5-4B | 3,944 rows | same as v2 | 89.4%, 87.0% (evaluated in 4-bit NF4, see below) |
| v3 `49435b6b-e05a-443f-803e-6ab13886419d` | Qwen3.5-2B | 4,867 rows (v2 + Invent), dataset `f66b28fb-5b6f-4f09-a41b-323b0c7eb450` | same as v2 | 93.9%, 95.7% |
| **v4** `b7d95316-a978-4c09-aef0-9bfd5ba6f357` | Qwen3.5-2B | 5,973 rows (v3 + WhatsApp-style Hinglish Invent), dataset `6e28c531-1502-4b98-9037-1308344f6f04` | same as v2 | **95.6%, 95.7%** |

AutoScientist's default recipe (v1) produced an adapter that still answered like a
chatbot. I set the hyperparameters by hand for v2 and kept them fixed for v3, v4 and the
4B run, so each comparison changes one thing: v2 to v3 adds the first Invent data, v3 to
v4 adds the second, v2 to 4B changes only the model size. v4 final training loss 0.072,
eval loss 0.124 (3 epochs).

**Model size.** The 4B run was not better. It could only be tested on a 6 GB laptop GPU
in 4-bit NF4 (bitsandbytes), which may cost accuracy, so the fair statement is "4B
served in 4-bit was worse than 2B in bf16 on this task", not "4B is worse". 2B also
keeps the adapter at 44 MB and the model on a laptop.

**Training data (v3, 4,867 rows, all synthetic).**

1. 48 hand-written seeds (16 per language), `hackathon/data/seed_train.csv`.
2. 618 Expand rows that passed the filter.
3. 3,278 rows generated with a large language model (LLM) to fill gaps the Expand
   output left: every red flag, denied and past emergencies, urgent, minor and
   no-symptom messages in all three languages. **These labels are LLM-generated
   (distilled from a hosted model).**
4. 923 Invent rows (Hinglish 341, English 378, French 213 by a heuristic; levels:
   emergency 456, urgent 295, minor 107, none 74).

Every row was checked by script (`hackathon/filter_grown.py`, `hackathon/merge_v3.py`):
exactly the four keys, allowed red flags only, a red flag needs an active symptom, no
symptom in two lists, no duplicates, and no near-duplicate (word Jaccard 0.7 or more) of
any held-out sentence. **No row was reviewed by hand before training.**

## Data analysis with Visualize

The author ran Adaption Visualize on the v3 training set (`triage-extraction-train-v3`,
4,867 rows) after the human-typed test (set 3, below) showed v3 failing on real
Hinglish. Screenshots are in `hackathon/figures/visualize_*.png`.

| Question asked in Visualize | What it found | What it means |
|---|---|---|
| Severity share by language | 2,084 English, 1,433 Hinglish, 1,350 French prompts; Visualize's own reading puts 42% emergency, 33% minor, 18% none and only 7% urgent, while our rules say about 20% urgent | Hinglish is the smallest group. The minor/urgent line is where Visualize, the non-clinician rater and the doctor all disagree with our rules |
| Most and least common red flags | All seven appear in 221 to 340 rows; 2,066 rows have at least one | No red-flag class is missing; red-flag coverage is not the problem |
| Hinglish chest pain, pressure or heaviness | Only 36 Hinglish chest-complaint prompts (plus 60 that deny one); all correctly labelled | Too few to learn "seene pe bhaari / dabav" wording: v3's two missed Hinglish heart-attack messages |
| Phone-style spellings ("h", "hora", "rha", "ni", "bhot", "m", "kr") | Only 142 of 1,433 Hinglish prompts (10%) use any of them; "hora" 1, "ni" 3, "bhot" 4, "m" 0 | **35 of the 41 real human-typed messages (85%) use them.** The training Hinglish is far cleaner than how people type, which explains the set-3 drop |
| Hinglish self-harm statements | 33 prompts, all labelled suicidal ideation + `self_harm_risk`; 29 of them use "khatam" in full, formal sentences | Labels are right but phrasing is narrow; v3 read "zeene ki icha khtm hogyi h" as itching |

**What we changed because of it.** We wrote a second Invent spec
(`hackathon/invent_prompt_sms.txt`) for 1,200 rows of WhatsApp-style Hinglish with short
spellings, everyday Hindi body and symptom words, and the weak topics above (chest,
fainting, overdose, self-harm). The spec describes general typing patterns and does not
contain any test sentence. v4 was trained on v3's data plus these rows, with the same
recipe. Result: on the 41 real messages accuracy went from 53.7% to 61.0% and
under-triage from 14.6% to 12.2%; on the 180 AI-written sentences accuracy went from
93.9% to 95.6% (Hinglish 90.0% to 98.3%). Emergency recall did not change on either set,
and Gemini is still far better on real Hinglish (85.4%).

## Evaluation

Two held-out sets, 180 sentences in total, written by hand and never uploaded to Adaption
or used for training. Set 1 has 60 sentences (20 per language). Set 2 has 120 (40 per
language: 42 emergency, 30 urgent, 24 minor, 24 none), written after v2 was trained. A
script (`hackathon/data/build_heldout2.py`) checks that none overlaps any training
sentence. Gold answers were written by an AI assistant and not reviewed by clinicians
(see the human reviews below). The level columns apply the repository's rules to the
model's findings and compare with the level the same rules give the gold findings, so
they measure extraction, not clinical correctness.

Reproduce: serve with `hackathon/serve_local.py --base Qwen/Qwen3.5-2B --adapter <dir> --bare`
and run `hackathon/eval/eval_extraction.py`; then `hackathon/eval/stats.py`. See
`hackathon/RUNBOOK.md`.

**Set 1 (60 sentences)**

| Model | Invalid | Accuracy | Emergency recall | Under-triage | Red-flag recall | Active F1 |
|---|---|---|---|---|---|---|
| Untuned Qwen3.5-2B | 3.3% | 46.7% | 25.9% | 35.0% | 20.8% | 0.308 |
| v2 | 0.0% | 96.7% | 96.3% | 1.7% | 95.8% | 0.633 |
| v3 | 0.0% | 98.3% | 96.3% | 1.7% | 91.7% | 0.643 |
| **v4** | 0.0% | 96.7% | 96.3% | 1.7% | 95.8% | 0.638 |
| 4B (4-bit) | 1.7% | 96.7% | 96.3% | 1.7% | 95.8% | 0.681 |
| Gemini 3.1 Flash-Lite | 0.0% | 90.0% | 96.3% | 1.7% | 100% | 0.708 |

**Set 2 (120 sentences)**

| Model | Invalid | Accuracy | Emergency recall | Under-triage | Red-flag recall | Active F1 |
|---|---|---|---|---|---|---|
| Untuned Qwen3.5-2B | 0.0% | 70.0% | 54.8% | 17.5% | 32.1% | 0.421 |
| v2 | 0.0% | 90.0% | 95.2% | 2.5% | 92.9% | 0.562 |
| v3 | 0.0% | 91.7% | 95.2% | 3.3% | 96.4% | 0.625 |
| **v4** | 0.0% | **95.0%** | 95.2% | 1.7% | 100% | 0.641 |
| 4B (4-bit) | not stated | 85.8% | 81.0% | 8.3% | 82.1% | 0.575 |
| Gemini 3.1 Flash-Lite | 0.0% | 89.2% | 100% | 0.0% | 100% | 0.589 |

**Per language, pooled (60 each, 23 emergencies each)**

| Language | Untuned acc. | v4 acc. | v4 emergencies caught | Gemini acc. | Gemini emergencies caught |
|---|---|---|---|---|---|
| English | 76.7% | 90.0% | 22/23 | 88.3% | 23/23 |
| Hinglish | 46.7% | 98.3% | 22/23 | 90.0% | 22/23 |
| French | 63.3% | 98.3% | 22/23 | 90.0% | 23/23 |

The biggest gain is Hinglish (+52 points), the language the untuned model handled worst.
On AI-written Hinglish v4 now matches Gemini on emergencies and beats it on accuracy;
on real human-typed Hinglish (set 3) it does not.

**Set 3: 41 human-typed Hinglish messages.** The author typed 41 messages on 19 Dec 2026
in `hackathon/collect/sentence_collector.html`, the way people text a clinic ("mera dil
bhot zor se beat krra h", "meine chuha marne wali dawa khali aur ab behoshi ari h").
They were written without labels; the AI assistant then wrote the gold findings before
any model was run on them (`hackathon/data/build_heldout3.py`; 10 emergency, 22 urgent,
3 minor, 6 none). None is a near-duplicate of a training row. This is the only test set
written by a person rather than an AI, so it is the closest to real use. It is small (one
writer, 41 messages, one language) and the gold labels are one reading of messy text.
Gemini's first pass hit rate limits; the failed calls were retried more slowly with the
same model and prompt.

| Model | Invalid | Accuracy | Emergency recall | Under-triage | Red-flag recall | Active F1 |
|---|---|---|---|---|---|---|
| Untuned Qwen3.5-2B | 0% | 56.1% | 50% (5/10) | 29.3% | 0% | 0.157 |
| v3 | 0% | 53.7% | 60% (6/10) | 14.6% | 25% | 0.277 |
| **v4** | 0% | **61.0%** | 60% (6/10) | **12.2%** | 25% | 0.358 |
| Gemini 3.1 Flash-Lite | 2.4% | 85.4% | 90% (9/10) | 4.9% | 100% | 0.634 |

v3's set-3 failures are of two kinds:
- *Misreading phone Hinglish:* "zeene ki icha khtm hogyi h" (lost the will to live) as
  itching; "chatthi m bhot zor se pain" (strong chest pain) as headache; "3 bar ki dawa 1
  bar mein leli" (triple dose) as dizziness only; "garmi se chakkar agye aur road p
  girgya" (fainted in the heat) as dizziness. Four missed emergencies.
- *Invented red flags:* a child's diarrhoea and a pregnant woman's fall as `active_seizure`,
  an itchy swollen eye and elderly parents' fall as `stroke_signs`, a pet-dog bite as
  `severe_bleeding`. These over-triage.

v4 still misses the same four emergencies (self-harm, triple dose, chest pain read as
back pain, heat fainting) and still invents some red flags (a pregnant woman's fall as
unresponsive, a hoarse throat as anaphylaxis, acid on the hand as poisoning), but fewer:
the child's diarrhoea, dog bite and swollen eye are now read correctly.

**Every v4 mistake on sets 1 and 2 (8 of 180).**

- *Missed emergencies (3), all under-triaged to urgent:* English "There is a deep cut on
  my arm and blood is soaking through the towel" (no `severe_bleeding` flag); Hinglish
  "Seene mein jalan aur dabav hai, baayein haath aur jabde tak dard jaa raha hai" (chest
  burning and pressure spreading to arm and jaw, read as "burning sensation, tingling");
  French "Je me suis évanoui dans le métro..." (fainted, read as dizziness only). v4 now
  catches "Seene pe bhaari patthar jaisa lag raha hai", which v2 and v3 missed, but
  misses the deep cut, which they caught.
- *Over-triage from wording (4):* "mild rash on neck", "scratchy throat", "red patches on
  forearms" are reasonable but not in the rules' exact minor list; "tummy ache" written
  as "abdominal pain", which the rules treat as an emergency.
- *Wrong red flag (1):* swollen cheek with toothache flagged as `anaphylaxis`.

**Every v3 mistake on sets 1 and 2 (11 of 180), for comparison.**

- *Missed emergencies (3), all under-triaged to urgent:*
  - Hinglish "Seene pe bhaari patthar jaisa lag raha hai, baayein haath mein bhi dard
    hai" (heavy weight on the chest, left arm pain) gave "back pain, arm pain".
  - Hinglish "Seene mein jalan aur dabav hai, baayein haath aur jabde tak dard jaa raha
    hai" (chest burning and pressure spreading to the left arm and jaw) gave "burning
    sensation, tingling sensation".
  - French "Je me suis évanoui dans le métro et j'ai encore la tête qui tourne"
    (fainted, still dizzy) gave "dizziness" only.

  The two Hinglish misses are the same pattern (the model does not map "seena"/"seene"
  plus pressure words to chest pain) and were also missed by v2, so this is a repeatable
  weakness, not noise. All three are the same misses as v2's.
- *Other under-triage (2):* Hinglish "ulti" (vomiting) read as "cough"; a Hinglish ankle
  sprain read as "rash". Both urgent cases called minor.
- *Over-triage from wording (2):* "scratchy throat" and "red patches on forearms" are
  reasonable findings, but the rules treat only exact terms ("sore throat", "rash") as
  minor, so they land in urgent.
- *Wrong findings that over-triage (4):* swollen cheek with toothache flagged as
  `anaphylaxis` (English and Hinglish), "tummy ache" written as "abdominal pain" (which
  the rules treat as an emergency), and a Hinglish cold given an invented "headache".

**Runs against the held-out sets (disclosed so the numbers can be weighed).** Set 1: six
runs (untuned, v1, v2, v3, 4B, v4) plus Gemini. Set 2: five (untuned, v2, v3, 4B, v4)
plus Gemini. Set 3: three (untuned, v3, v4) plus Gemini. Each model was evaluated once
per set. v4's extra data was specified after seeing v3 fail on set 3, so set 3 is
partly a development set for v4; the spec names general typing patterns, not test
sentences. No training data, recipe or prompt was
tuned on a held-out result: v3 differs from v2 only by the Invent data (requested with
a general spec for messy Hinglish, French and English messages, not with the missed
sentences), and its recipe is v2's. The author had seen v2's held-out errors before
writing that spec, so the held-out sets are not perfectly untouched for v3. The release
choice of v4 was made on these held-out numbers (v4 vs v3 on sets 1 and 2 is not
significant; on set 3 v4 is better, but that set informed v4's data).

**Dev set (151 rows split from the training mix, same generator, so optimistic):**
untuned 58.9% accuracy and 55.7% emergency recall; v2 97.4% and 100%.

## Human review of the labels and of v2

These reviews were run on the v2 release and on the test labels (which v3 shares).

**Blind review by one non-clinician (English and Hinglish only).** One person rated 189
messages blind (120 held-out sentences, 69 random training rows) on four levels. French
was left out (the rater does not read it), so French labels are **not** human-reviewed.

| Messages | n | Agreement with our label | Cohen's kappa |
|---|---|---|---|
| Held-out set 1 | 40 | 77.5% | 0.67 |
| Held-out set 2 | 80 | 75.0% | 0.65 |
| Training rows | 69 | 63.8% | 0.50 |

Most disagreements are at the minor/urgent boundary (the rater called colds and coughs
urgent) and on moderate cases the rater called emergencies. In 6 cases the rater called an
emergency label less urgent (2 suicidal statements, 1 sudden slurred speech, 3 tongue or
lip swelling with wheezing); those labels were kept, as standard first-aid guidance treats
them as emergencies.

**Clinician spot-check (one doctor, English and Hinglish only).** A doctor, as reported by
the author (credentials not verified by this card; not named), rated 108 messages blind
(4 marked "not sure" and left out). The set was **not random**: it holds every message
the first rater disagreed with (54) plus 54 where they agreed.

| Messages | n | Doctor agrees with our label | Cohen's kappa |
|---|---|---|---|
| Held-out set 1 | 18 | 94.4% | 0.92 |
| Held-out set 2 | 47 | 85.1% | 0.80 |
| Training rows | 39 | 53.8% | 0.38 |

- The doctor agreed with all 21 emergency-labelled held-out messages he rated.
- Of the 6 cases the first rater rated lower, the doctor agreed "emergency" on 4 and chose
  "urgent" for the Hinglish suicidal statement and the Hinglish slurred speech. Our labels
  were kept, but these two are genuinely arguable.
- Training labels are noisier than test labels (53.8%), mostly at the minor/urgent and
  urgent/emergency boundaries. Cleaning them is the clearest next improvement.
- On the 65 held-out messages he rated, v2 agrees with him 84.6% of the time, Gemini
  75.4%, the untuned model 56.2%. Of the 23 he called emergencies, v2 and Gemini each
  caught 21; the untuned model 9 of 22.

One clinician, a non-random sample, and no clinical validation of the tool. No label was
changed because of either rater.

## Limits of this evaluation (TRIPOD+AI style)

- **Small n.** 69 emergencies: one miss moves emergency recall by 1.4 points, and the 95%
  interval for 66/69 is 87.8% to 99.1%. No regulatory "acceptable under-triage" rate is
  claimed; published symptom-checker studies ask for far larger samples.
- **Synthetic text only.** Test sentences and gold answers were written by the same AI
  assistant that wrote the seeds; real patient messages are messier. Not tested on real
  patients, speech-to-text errors, or prospectively.
- **Distilled labels.** Most training labels come from a hosted LLM, so a hosted-LLM
  baseline can look unusually close.
- **Shared rules.** Labels and predictions use the same rules engine, so this measures
  extraction against those rules, not clinical correctness (see `CLINICAL_SAFETY_AUDIT.md`).
- **No subgroup analysis** by age, sex or dialect beyond the three languages.
- **Not applicable yet:** CONSORT-AI and DECIDE-AI (no trial or live deployment).

## Intended use

- Studying whether a small local model can replace a hosted API for symptom extraction.
- Running a triage prototype without sending text to a third party, with a clinician
  reviewing every output.

## Out of scope

- Real patient care or any real triage decision.
- Diagnosis, treatment advice, or reassurance.
- Languages and dialects not listed above. Hindi in Devanagari script was not trained or
  evaluated; only romanised Hindi (Hinglish) was.
- Children, pregnancy and other groups not specifically covered by the test sets.
- Inputs over 2,000 characters, or text that is not a symptom description.

## Known failure modes

- Misreads real phone-typed Hinglish far more often than the AI-written tests suggest
  (61% accuracy on 41 human-typed messages, against 85% for a hosted API), including
  self-harm, overdose and chest-pain messages. Also misses some Hinglish heart-attack
  wording built on "seene" plus pressure or burning. A missed red flag means the rules can under-triage.
  In the app, a deterministic keyword check re-asks the model for a few emergency topics;
  it does not cover everything.
- Over-calls facial or cheek swelling as anaphylaxis.
- Writes a different English term from the rules' exact minor list ("scratchy throat"),
  which over-triages.
- May treat a recently resolved serious symptom as past; the rules then do not raise the
  level.
- Can return invalid JSON (0% on 180 held-out sentences, but that is a small sample).
  The app treats this as an error, not as "no symptoms".
- Without the adapter weights applied (see the weight-name warning) the base model
  answers like a chatbot and scores far lower.

## Licence and data

Model licence: Apache-2.0, following the base model Qwen/Qwen3.5-2B. Seed data and code:
MIT. No real patient data was used at any stage. Part of the training data was generated
with a hosted LLM API; check that provider's terms of use before any commercial use.

## Citation / contact

Author: Farhan (GitHub farhanitrate0). Code and eval: https://github.com/farhanitrate0/Clinical-triage-dashboard
