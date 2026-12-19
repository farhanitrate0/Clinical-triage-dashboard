# Runbook

What was done (all through the Adaption API, scripts in this folder) and what is left for you.

## Reproduce

1. `python hackathon/data/build_data.py` builds the seed set and the held-out set (never upload the held-out set).
2. `python hackathon/gen_gemini.py`, `filter_grown.py`, `merge_train.py` build `run/train.csv` (3,944 rows).
3. `python hackathon/adaption_run.py upload-train` then `train` (set `TRAIN_EXTRA` to the hyperparameters in MODEL_CARD.md, `ATTEMPT=2`, `MAX_ITERATIONS=1`), `wait` to download the adapter.
4. The export names weights `model.language_model.*`; rename the prefix to `model.` for a text-only load (see MODEL_CARD.md, "How to load it"). `hackathon/run/export_v2/` already has both versions.
5. `python hackathon/serve_local.py --base Qwen/Qwen3.5-2B --adapter <dir> --bare`, then `TRIAGE_BACKEND=local LOCAL_MODEL=x LOCAL_BARE_PROMPT=1 python hackathon/eval/eval_extraction.py --name my-run`.

## Your steps

1. Hugging Face: the model is uploaded **private** at Farhanitrate0/triage-extractor-qwen3.5-2b-lora. Read the card, then Settings, make it public.
2. Kaggle: upload the folder `hackathon/run/export_v2` as a new Model (copy the card text from MODEL_CARD.md; licence Apache-2.0).
3. Optional: when your Gemini quota resets, run `python hackathon/eval/eval_extraction.py --name gemini --pause 4` (with `GOOGLE_API_KEY` set and no `TRIAGE_BACKEND`), then `python hackathon/eval/compare.py base tuned-v2 gemini` and add the row to the model card. Only add it if the invalid rate is low.
4. Submit on HackCulture with the text in SUBMISSION.md. Confirm the exact cutoff time on 19 Dec, and ask whether pre-existing code is allowed (see the note at the bottom of SUBMISSION.md).
5. Post on LinkedIn and add the link.
6. Review `git status`, then commit and push yourself. Nothing is pushed yet. Never commit `api.env` or `hackathon/run/`.
