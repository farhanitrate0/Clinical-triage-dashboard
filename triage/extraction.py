"""Symptom extraction with Gemini, through its OpenAI-compatible endpoint."""

import logging
import os

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from triage.schemas import SymptomExtraction

logger = logging.getLogger(__name__)

BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_MODEL = "gemini-3.1-flash-lite"

SYSTEM_PROMPT = """\
You extract clinical findings from a patient's own words.

The text may use slang, transliterated Hinglish, French split negations or double
negatives. Translate every finding into short standard English medical terms.

- active_symptoms: what the patient has right now.
- negated_symptoms: what the patient explicitly denies.
- past_symptoms: what has resolved or is no longer active.
- red_flags: only emergencies that are present right now.

Never infer a symptom that was not described. For greetings, microphone tests or
other non-medical text, return four empty lists."""

PROMPT = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT + "{feedback}"), ("human", "{text}")]
)


def _feedback(issues: list[str]) -> str:
    if not issues:
        return ""
    return (
        "\n\nA check of your previous answer found: "
        + "; ".join(issues)
        + ". Read the text again and correct the answer. "
        "Still never add a symptom that was not described."
    )


class ExtractionError(RuntimeError):
    """The model could not be reached or gave an unusable answer.

    Callers must not treat this as "no symptoms".
    """


def extract_symptoms(text: str, issues: list[str] | None = None) -> SymptomExtraction:
    """`issues` are problems found in an earlier answer for the same text."""
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        logger.error("GOOGLE_API_KEY is not set")
        raise ExtractionError("GOOGLE_API_KEY is not set")

    try:
        llm = ChatOpenAI(
            model=os.environ.get("GEMINI_MODEL", DEFAULT_MODEL),
            api_key=api_key,
            base_url=BASE_URL,
            temperature=0,
            timeout=30,
            max_retries=2,
        )
        chain = PROMPT | llm.with_structured_output(
            SymptomExtraction, method="function_calling"
        )
        result = chain.invoke({"text": text, "feedback": _feedback(issues or [])})
    except Exception as error:
        # The error type only: messages can echo patient text.
        logger.error("Symptom extraction failed: %s", type(error).__name__)
        raise ExtractionError("Symptom extraction failed") from error

    if result is None:
        logger.error("Symptom extraction returned no structured output")
        raise ExtractionError("No structured output")
    return result
