# Experiment: LoRA urgency classifier

Can a small fine-tuned model sort symptom sentences by urgency, locally and without an API?

This is a proof of concept. **All data was written by an AI assistant, not collected from patients or labelled by clinicians**, and the classifier is not used by the dashboard.

## Setup

- **Model:** XLM-RoBERTa base with LoRA (rank 8), four classes: emergency, urgent, minor, no current symptoms.
- **Training data:** 3,330 sentences generated from templates in English, romanised Hindi and French ([make_train_data.py](make_train_data.py)).
- **Test data:** 120 separately written sentences, 40 per language ([data/test.tsv](data/test.tsv)).
- **Training:** 4 epochs, batch size 16, learning rate 2e-4, 10% warmup, gradient clipping 1.0, three seeds.

## Results

Mean of three seeds on the test set:

| | Accuracy | Macro F1 | Emergency recall | Under-triage rate |
|---|---|---|---|---|
| All | 65.0% | 0.656 | 66.7% | 10.6% |
| English | 71.7% | 0.690 | 66.7% | 13.3% |
| French | 62.5% | 0.635 | 56.7% | 11.7% |
| Hinglish | 60.8% | 0.598 | 76.7% | 6.7% |

Accuracy ranged from 62.5% to 69.2% across seeds. Guessing one class would score 25%.

**The model is not usable for triage:** it misses one emergency in three. A likely reason is that template sentences are far less varied than the test sentences, though this has not been tested.

## Comparison with the Gemini pipeline

On the same 120 sentences, Gemini extraction with verification and rules (`gemini-3.1-flash-lite`, one run) scored 90.0% accuracy, 100% emergency recall and 0% under-triage ([results/pipeline_gemini-3.1-flash-lite.json](results/pipeline_gemini-3.1-flash-lite.json)). Two sentences were retried by verification and one stayed unverified; the effect of verification on accuracy was not measured separately.

The comparison favours the pipeline: its rules define the labels. A stroke-sign check was added after this run; applied to the saved answers it raises no new issues, so these numbers are unchanged.

## First configuration

The first attempt used learning rate 5e-4 with no warmup or clipping. One seed diverged in the last epoch (25% accuracy); the other two reached 70-71% accuracy and 67-73% emergency recall ([results/lora_first_config.json](results/lora_first_config.json)). The settings were changed because of the training loss spike. The test set had been seen by then, so treat the second run's numbers as indicative.

## Not yet done

- Clinician-written or clinician-labelled data.
- A local LLM for symptom extraction.

## Reproduce

Run from the repository root:

```bash
pip install -r requirements.txt -r research/requirements.txt
python research/make_train_data.py
python research/train_lora.py       # a few minutes on a 6 GB GPU
python research/eval_pipeline.py    # needs GOOGLE_API_KEY; up to 3 model calls per sentence
```
