# Clinical Safety and Audit Documentation

## Intended Use
The Clinical Triage Dashboard is an experimental prototype for studying how language-model extraction can be combined with rule-based triage. It is not for real patients.

* It suggests a CTAS level from a symptom description. It does not diagnose.
* Any output needs review by a qualified clinician.
* It has not been clinically validated or assessed against any regulatory standard (for example HIPAA or GDPR).

## Decision Path
* The language model extracts findings. It does not choose the level.
* Deterministic checks compare the findings with the patient's text. A mismatch is sent back to the model, at most twice.
* If the mismatch remains, a level 1 or 2 result is shown with a warning, and any lower level is withheld for a clinician.
* Fixed rules in `triage/rules.py` choose the level and state the finding that caused it.
* If the model call fails or returns no structured output, no level is given and the user is told to assess manually.
* If no current symptoms are identified, no level is given.

## Data Handling
* Symptom text is sent to Google's Gemini API, and recordings to Google's speech recognition service. Retention there follows Google's terms.
* With `TRIAGE_BACKEND=local`, symptom text goes only to the server named by `LOCAL_BASE_URL` instead of Google. Recordings still go to Google's speech recognition service. A local model has not been evaluated for safety yet (see `hackathon/`); a small model can return invalid JSON, which the app treats as a failed extraction, not as "no symptoms".
* The application code does not write patient text or audio to disk, and does not log their content.
* The public interface has no authentication or rate limiting.

## Known Failure Modes
* **Missed or mistranslated symptoms:** the rules only see what the model extracted. Verification catches only a few emergency topics, by keyword.
* **False alarms from verification:** an unrelated use of a word (such as a blood test in Hinglish) can send a case to clinician review.
* **Unlisted emergencies:** an emergency with no red flag or keyword is rated Level 3, which under-triages it.
* **Past and denied findings:** a recently resolved serious symptom does not raise the level.
* **Over-triage:** words such as "severe" raise the level to 2 whatever they describe.
* **Speech errors:** recognition is US English only. Check the transcript before running triage.
* **Model changes:** the hosted model can change behaviour without any change to this code.

## Not Yet Done
Accuracy and under-triage have been measured only on 120 synthetic sentences written by an AI assistant. There is no clinical validation and no bias evaluation.
