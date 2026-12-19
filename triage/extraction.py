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


LOCAL_BASE_URL = "http://localhost:11434/v1"  # Ollama's default
LOCAL_JSON_INSTRUCTION = """

Answer with one JSON object and nothing else, with exactly these keys:
{"active_symptoms": [...], "negated_symptoms": [...], "past_symptoms": [...], \
"red_flags": [...]}
red_flags may only contain: unresponsive_or_not_breathing, active_seizure, \
anaphylaxis, stroke_signs, severe_bleeding, poisoning_or_overdose, self_harm_risk."""
LOCAL_SYSTEM_PROMPT = SYSTEM_PROMPT + LOCAL_JSON_INSTRUCTION


def parse_extraction(content: str) -> SymptomExtraction:
    """Parse a JSON answer from a model that has no structured-output mode."""
    content = content.strip()
    if content.startswith("```"):
        content = content.strip("`").removeprefix("json").strip()
    start, end = content.find("{"), content.rfind("}")
    if start == -1 or end < start:
        raise ValueError("no JSON object")
    return SymptomExtraction.model_validate_json(content[start : end + 1])


def _extract_local(text: str, issues: list[str]) -> SymptomExtraction:
    """Ask an OpenAI-compatible local server (Ollama, vLLM, llama.cpp) for JSON."""
    try:
        llm = ChatOpenAI(
            model=os.environ["LOCAL_MODEL"],
            api_key=os.environ.get("LOCAL_API_KEY", "local"),
            base_url=os.environ.get("LOCAL_BASE_URL", LOCAL_BASE_URL),
            temperature=0,
            timeout=120,
            max_retries=1,
        )
        if os.environ.get("LOCAL_BARE_PROMPT") == "1":
            # The fine-tuned model was trained on the bare message, with no
            # instructions, so it gets only the message (no retry feedback).
            messages = [("human", text)]
        else:
            messages = [
                ("system", LOCAL_SYSTEM_PROMPT + _feedback(issues)),
                ("human", text),
            ]
        reply = llm.invoke(messages)
        return parse_extraction(str(reply.content))
    except Exception as error:
        # The error type only: messages can echo patient text.
        logger.error("Local symptom extraction failed: %s", type(error).__name__)
        raise ExtractionError("Symptom extraction failed") from error


def extract_symptoms(text: str, issues: list[str] | None = None) -> SymptomExtraction:
    """`issues` are problems found in an earlier answer for the same text.

    TRIAGE_BACKEND=local uses LOCAL_MODEL on LOCAL_BASE_URL instead of Gemini, so
    patient text stays on the machine that runs the model.
    """
    if os.environ.get("TRIAGE_BACKEND", "gemini") == "local":
        return _extract_local(text, issues or [])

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
