"""The local (OpenAI-compatible) extraction backend, with a fake server client."""

import pytest

from triage import extraction
from triage.extraction import ExtractionError, extract_symptoms, parse_extraction


class FakeLLM:
    answer = ""
    seen = []

    def __init__(self, **kwargs):
        FakeLLM.seen.append(kwargs)

    def invoke(self, messages):
        FakeLLM.seen.append(messages)

        class Reply:
            content = FakeLLM.answer

        return Reply()


@pytest.fixture
def local(monkeypatch):
    monkeypatch.setenv("TRIAGE_BACKEND", "local")
    monkeypatch.setenv("LOCAL_MODEL", "triage-extractor")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(extraction, "ChatOpenAI", FakeLLM)
    FakeLLM.seen = []
    return FakeLLM


def test_local_backend_needs_no_google_key(local):
    local.answer = (
        '{"active_symptoms": ["chest pain"], "negated_symptoms": [],'
        ' "past_symptoms": [], "red_flags": []}'
    )
    assert extract_symptoms("chest pain").active_symptoms == ["chest pain"]
    assert local.seen[0]["model"] == "triage-extractor"
    assert local.seen[0]["base_url"] == extraction.LOCAL_BASE_URL


def test_json_in_a_code_fence_is_accepted():
    answer = parse_extraction(
        '```json\n{"active_symptoms": [], "negated_symptoms": [],'
        ' "past_symptoms": [], "red_flags": ["active_seizure"]}\n```'
    )
    assert answer.red_flags == ["active_seizure"]


@pytest.mark.parametrize(
    "bad",
    [
        "I think the patient has a cold.",
        '{"active_symptoms": "cough"}',
        '{"active_symptoms": [], "negated_symptoms": [], "past_symptoms": [],'
        ' "red_flags": ["made_up_flag"]}',
    ],
)
def test_unusable_answer_is_an_error_not_no_symptoms(local, bad):
    local.answer = bad
    with pytest.raises(ExtractionError):
        extract_symptoms("anything")


def test_missing_local_model_is_an_error(monkeypatch):
    monkeypatch.setenv("TRIAGE_BACKEND", "local")
    monkeypatch.delenv("LOCAL_MODEL", raising=False)
    with pytest.raises(ExtractionError):
        extract_symptoms("anything")


def test_feedback_reaches_the_local_model(local):
    local.answer = (
        '{"active_symptoms": [], "negated_symptoms": [], "past_symptoms": [],'
        ' "red_flags": []}'
    )
    extract_symptoms(
        "text", issues=["the text mentions chest but no finding covers it"]
    )
    system_message = local.seen[1][0][1]
    assert "the text mentions chest" in system_message


def test_bare_prompt_sends_only_the_message(local, monkeypatch):
    monkeypatch.setenv("LOCAL_BARE_PROMPT", "1")
    local.answer = (
        '{"active_symptoms": [], "negated_symptoms": [], "past_symptoms": [],'
        ' "red_flags": []}'
    )
    extract_symptoms("my message", issues=["ignored in bare mode"])
    assert local.seen[1] == [("human", "my message")]
