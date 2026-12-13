# Clinical Safety and Audit Documentation

## Intended Use
The Clinical Triage Dashboard is an experimental prototype for studying how language-model extraction can be combined with rule-based triage. It is not for real patients.

* It suggests a CTAS level from a symptom description. It does not diagnose.
* Any output needs review by a qualified clinician.
* It has not been clinically validated or assessed against any regulatory standard (for example HIPAA or GDPR).

## Decision Path
* The language model extracts findings. It does not choose the level.
* Fixed rules in `triage/rules.py` choose the level and state the finding that caused it.
* If the model call fails or returns no structured output, no level is given and the user is told to assess manually.
* If no current symptoms are identified, no level is given.

## Data Handling
* Symptom text is sent to Google's Gemini API, and recordings to Google's speech recognition service. Retention there follows Google's terms.
* The application code does not write patient text or audio to disk, and does not log their content.
* The public interface has no authentication or rate limiting.

## Known Failure Modes
* **Missed or mistranslated symptoms:** the rules only see what the model extracted.
* **Unlisted emergencies:** an emergency with no red flag or keyword is rated Level 3, which under-triages it.
* **Past and denied findings:** a recently resolved serious symptom does not raise the level.
* **Over-triage:** words such as "severe" raise the level to 2 whatever they describe.
* **Speech errors:** recognition is US English only. Check the transcript before running triage.
* **Model changes:** the hosted model can change behaviour without any change to this code.

## Not Yet Done
No accuracy, under-triage or bias evaluation has been carried out.
