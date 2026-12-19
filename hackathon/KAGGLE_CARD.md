# Model Summary

A LoRA adapter for Qwen3.5-2B that reads a short patient message in English, romanised Hindi (Hinglish) or French and returns the clinical findings as JSON. It is the extraction step of [Clinical-triage-dashboard](https://github.com/farhanitrate0/Clinical-triage-dashboard), where fixed, readable rules then suggest a CTAS triage level. The model never chooses the level itself. The app currently uses the hosted Gemini API for this step; this model tests whether a small open model can do it on the device, so patient text never leaves the machine.

Built with Adaption (Invent a Dataset, Expand, AutoScientist, Visualize) for the Adaptive Intelligence Challenge, December 2026.

On 180 held-out synthetic test sentences: accuracy 62.2% (untuned) to **95.6%**, emergency recall 43.5% to **95.7%**, 0% invalid output. More accurate than Gemini 3.1 Flash-Lite (89.4%, McNemar p = 0.027), but Gemini catches 2 more of 69 emergencies. On 41 real human-typed Hinglish messages it is weaker: 61.0% vs Gemini's 85.4%.

> **Research prototype. Not a medical device. Not clinically validated.** Trained and tested on synthetic text only. Do not use it for real patients or any clinical decision.

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-2B", dtype="bfloat16")
model = PeftModel.from_pretrained(base, "<path to this model variation>")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B")

msgs = [{"role": "user", "content": "Seene mein tez dard hai aur saans phool rahi hai"}]
inputs = tok.apply_chat_template(
    msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True
)
out = model.generate(**inputs, max_new_tokens=200, do_sample=False)
n = inputs["input_ids"].shape[1]
print(tok.decode(out[0][n:], skip_special_tokens=True))
```

**Input:** one patient message as the user turn, up to about 2,000 characters, with no system prompt (the model was trained on the bare message). Use greedy decoding.

**Output:** one JSON object with four lists:

```json
{"active_symptoms": ["severe chest pain", "shortness of breath"],
 "negated_symptoms": [],
 "past_symptoms": [],
 "red_flags": []}
```

Findings are short English medical terms whatever the input language. `red_flags` may only contain `unresponsive_or_not_breathing`, `active_seizure`, `anaphylaxis`, `stroke_signs`, `severe_bleeding`, `poisoning_or_overdose`, `self_harm_risk`.

**Known, preventable failure:** the root `adapter_model.safetensors` has its weight names renamed for the text-only `AutoModelForCausalLM` load above. The untouched Adaption export in `as_exported/` uses the multimodal layout; loading it with `AutoModelForCausalLM` makes PEFT skip every adapter weight with only a warning, and you silently get the untuned model. Check that no "missing adapter keys" warning appears. A quickstart notebook (`kaggle_quickstart.ipynb`) is included.

## System

Part of a system. The model only extracts findings; the triage level comes from fixed Python rules in the Clinical-triage-dashboard repo (`triage/rules.py`), which report which finding caused the level. The model's JSON must be validated (four keys, allowed red flags) before use; invalid output should fall back to escalation or human review. Every suggested level must be reviewed by a qualified clinician.

## Implementation requirements

Training ran on Adaption's AutoScientist service (managed cloud GPUs; exact hardware and energy use are not reported by the service). Five runs in total; the full project used 300 Adaption credits. Recipe for the released run: LoRA r16, alpha 32, 3 epochs, learning rate 2e-4, batch 8, cosine schedule, loss on the completion only. Final training loss 0.072, eval loss 0.124.

Inference was run on a 6 GB laptop GPU in bfloat16 with transformers and PEFT. Latency was not formally measured.

# Model Characteristics

## Model initialization

Fine-tuned (LoRA) from the pre-trained Qwen/Qwen3.5-2B. Not trained from scratch.

## Model stats

Base model: about 2B parameters. Adapter: rank-16 LoRA, about 44 MB. The base model is required at load time.

## Other details

Not pruned. The released weights are not quantized (bfloat16). A Qwen3.5-4B comparison run in 4-bit NF4 was worse on this task (89.4% accuracy, 87.0% emergency recall), so the 2B model was released. No differential privacy techniques were used; the training data is fully synthetic and contains no real patient information.

# Data Overview

## Training data

5,973 synthetic rows, all checked by script:

1. 48 hand-written seed sentences (16 per language).
2. 618 rows from Adaption Expand that passed validation.
3. 3,278 rows generated with a large language model to fill gaps (every red flag, denied and past emergencies, all severity levels, all three languages). These labels are LLM-generated.
4. 923 rows from Adaption Invent a Dataset, built from a written behaviour spec (messy phone-typed text, hard negatives, exact JSON rules).
5. 1,106 WhatsApp-style Hinglish rows from a second Invent spec, written after Visualize showed that only 10% of the training Hinglish used phone spellings, against 85% of real messages.

Pre-processing: exactly four keys, allowed red flags only, a red flag needs an active symptom, no symptom in two lists, exact duplicates removed, and any row with word Jaccard similarity 0.7 or more to a test sentence removed. Rows were not reviewed by hand before training.

## Demographic groups

The data has no demographic attributes (age, sex, ethnicity). The only group variable is language: English, Hinglish and French.

## Evaluation data

Three held-out sets, never trained on:

- Set 1: 60 hand-written sentences (20 per language).
- Set 2: 120 sentences (40 per language), written separately.
- Set 3: 41 Hinglish messages typed on a phone by the author, the closest to real use.

Training data is synthetic and cleaner than real messages; set 3 shows the gap. The v4 data spec was written after seeing v3's set-3 failures (it contains none of the test sentences), so set 3 is not a fully untouched test for v4.

# Evaluation Results

## Summary

Pooled sets 1 and 2 (180 sentences, 69 emergencies), 95% intervals in brackets:

| System | Accuracy | Emergency recall | Under-triage | Over-triage |
|---|---|---|---|---|
| Qwen3.5-2B untuned | 62.2% | 43.5% | 23.3% | 14.4% |
| **This model (v4)** | **95.6% [91.5-97.7]** | **95.7% (66/69) [87.8-99.1]** | **1.7%** | **2.8%** |
| Gemini 3.1 Flash-Lite | 89.4% | 98.6% (68/69) | 0.6% | 10.0% |

Paired McNemar tests: v4 vs untuned p < 0.001; v4 vs Gemini p = 0.027 (v4 more accurate). Full results, every error, and the scripts to reproduce them: [GitHub](https://github.com/farhanitrate0/Clinical-triage-dashboard/blob/main/hackathon/MODEL_CARD.md) and [Hugging Face](https://huggingface.co/Farhanitrate0/triage-extractor-qwen3.5-2b-lora).

## Subgroup evaluation results

By language on sets 1 and 2: English 90.0%, Hinglish 98.3%, French 98.3%. On set 3 (real phone-typed Hinglish): untuned 56.1%, v3 53.7%, **v4 61.0%**, Gemini 85.4%; v4 caught 6 of 10 emergencies against Gemini's 9. The main failure is informal Hinglish wording for chest pain, fainting and breathlessness, which the model under-triages.

## Fairness

Fairness was defined as equal performance across the three languages, measured with accuracy, emergency recall and under-triage per language against the untuned model and Gemini. On AI-written test sentences the gap between languages is small. On real phone-typed Hinglish it is large, so the model does not yet serve Hinglish speakers as well as the hosted baseline. Targeted Hinglish data improved this from 53.7% to 61.0%, but it is not closed.

## Usage limitations

Triage is a sensitive use case: a missed emergency can cause serious harm. The model misses about 1 in 23 emergencies on synthetic text and 4 in 10 on real Hinglish messages. It has not been tested on real patient messages, other languages, long histories or children. Use only for research, always with clinician review and an escalation path when output is invalid or uncertain.

## Ethics

Risks considered: under-triage of emergencies, weaker performance on informal Hinglish, and privacy of patient text. Mitigations: no real patient data was used; the model runs locally so text is not sent to a third party; the triage level comes from transparent rules, not the model; errors are weighted so that missed emergencies count far more than over-calls; every test error and the number of runs against each test set are published; the card states plainly that it is not a medical device.
