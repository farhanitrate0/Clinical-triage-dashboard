# HackCulture submission text

**Written for:** HackCulture form and Adaption judges. Every number here is in
`hackathon/MODEL_CARD.md` and reproduces with `python hackathon/eval/stats.py tuned-v4`.

## Title

triage-extractor-qwen3.5-2b-lora: an open multilingual (English, Hinglish, French) symptom extractor that keeps patient text on the device

## Idea description (short version, about 150 words)

Clinical-triage-dashboard is an existing research prototype that sends patient text to
Gemini, extracts structured findings, and applies fixed CTAS rules. That API call is its
biggest privacy limit. With Adaption's Invent a Dataset, Expand, Blueprint, AutoScientist
and Visualize I trained a 2B open model to do the extraction, in English, Hinglish and
French. On 180 held-out sentences, Qwen3.5-2B went from 62.2% to 95.6% accuracy and from
43.5% to 95.7% emergency recall, with 0% invalid output. It is more accurate than Gemini
3.1 Flash-Lite (95.6% vs 89.4%, McNemar p = 0.027) with a quarter of its over-triage, but
misses 2 more of 69 emergencies. On 41 WhatsApp-style Hinglish messages that I typed
myself it is much weaker: 61% accuracy against Gemini's 85%. Visualize showed why: only
10% of the training Hinglish used phone spellings. A second Invent round targeting this
lifted it from 54% to 61%. Weights, model card, eval and stats scripts are open. Research
prototype on synthetic data, not a medical device.

## Mapping to the judging criteria

1. **Measurable improvement over baseline.** From the untuned Qwen3.5-2B to v4, on 180 held-out sentences (two sets, same script), with 95% intervals:
   - accuracy 62.2% to 95.6% [91.5-97.7];
   - emergency recall 43.5% to 95.7% [87.8-99.1];
   - under-triage 23.3% to 1.7%;
   - invalid output 1.1% to 0%;
   - safety-weighted error cost per 100 messages 111.1 to 4.4.

   The paired McNemar test gives p < 0.001. Hinglish rises from 46.7% to 98.3%.

   **Against the hosted Gemini 3.1 Flash-Lite**, v4 is more accurate (95.6% vs 89.4%, p = 0.027) and over-triages less (2.8% vs 10.0%), but catches 66 of 69 emergencies against Gemini's 68.

   **On 41 human-typed Hinglish messages:** untuned 56.1%, v3 53.7%, v4 61.0%, Gemini 85.4%. Reported as the main limit, with every mistake.
2. **Quality and originality of the dataset.** 5,973 rows in three languages, built in layers:
   - 48 hand-written seeds;
   - 618 audited Expand rows (1,011 of 2,048 rejected);
   - 3,278 targeted generated rows;
   - 923 rows from a first Invent spec;
   - 1,106 rows from a second Invent spec for WhatsApp-style Hinglish, written because of what Visualize found.

   Every row is checked by script: schema, rule-derived label, duplicates, and no near-copy of any of the three test sets. Labels were checked blind by a non-clinician (189 messages) and by a doctor (108 of the trickiest). The doctor agreed with every emergency label in the test sets. There is a third test set of human-typed messages.
3. **Real-world applicability.** Indian patients often write in Hinglish, and triage text should not leave the clinic. The model plugs into a live app through one setting (`TRIAGE_BACKEND=local`), runs on a 6 GB laptop GPU, has a 44 MB adapter and costs nothing per message. Honest limit: on real phone-typed Hinglish it is clearly behind a hosted API, and nothing is clinically validated.
4. **Use of Adaptive Data, AutoScientist and Visualize.** Each tool did a different job, and we report every run, including the two we chose not to use:
   - **Expand** grew the seeds. We audited the output and kept 618 rows.
   - **Invent a Dataset** was used twice:
     - first spec: 923 rows, accuracy 92.2% to 93.9%;
     - second spec, written after Visualize: 1,106 phone-typed Hinglish rows. Accuracy went to 95.6% on the AI-written tests and from 53.7% to 61.0% on real Hinglish.
   - **Blueprint** rewrote the labels under safety rules. It changed 3.3% of the triage levels with a mixed safety effect, so we did not use it blind.
   - **Preference pairs** were judged too weak for DPO: only 29 of 3,469 targeted under-triage.
   - **AutoScientist** ran five trainings. Its default recipe failed; v2, v3 and v4 worked; and a 4B size comparison did worse.
   - **Visualize** asked five questions of the training set. It found:
     - Hinglish is the smallest group;
     - only 36 rows are Hinglish chest complaints;
     - only 10% of Hinglish rows use phone spellings, against 85% of the human-typed test;
     - the self-harm phrasing is narrow.

     Those findings drove the v4 data. Screenshots are in `hackathon/figures/`.
5. **Open release quality.** Weights on Hugging Face and Kaggle, plus a Kaggle quickstart notebook, and:
   - a fixed-weight-name note (Adaption's export would otherwise load silently as the untuned model);
   - a model card with confidence intervals, paired tests, per-language results, every mistake, the number of runs against each test set and TRIPOD+AI-style limits;
   - the three test sets, the eval, stats and chart scripts, and the commands to reproduce every number.

## Links to submit

- Hugging Face model: https://huggingface.co/Farhanitrate0/triage-extractor-qwen3.5-2b-lora (make public before submitting)
- Kaggle model: (add after uploading the folder `hackathon/run/export_v4`)
- GitHub repository: https://github.com/farhanitrate0/Clinical-triage-dashboard (folder `hackathon/`)
- Social post: (add the LinkedIn link)
- Live app: https://clinical-triage-dashboard.onrender.com (runs on Gemini; the local model needs a GPU)

## Note on pre-existing code

The app (`triage/`, `app.py`, `research/`) existed before the challenge. Everything under
`hackathon/`, the `TRIAGE_BACKEND` switch and its tests, the dataset, the training runs,
the eval and the model card were made for the challenge.
