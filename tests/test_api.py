"""API tests. The language model is replaced, so no key or network is needed."""

import io
import wave

import pytest
from fastapi.testclient import TestClient

from triage import extraction, transcription
from triage.api import app
from triage.schemas import SymptomExtraction

client = TestClient(app)


def test_triage_returns_level_and_findings(monkeypatch):
    fake = SymptomExtraction(
        active_symptoms=["chest pain"],
        negated_symptoms=["fever"],
        past_symptoms=[],
        red_flags=[],
    )
    monkeypatch.setattr(extraction, "extract_symptoms", lambda text, issues=None: fake)

    response = client.post("/triage", json={"text": "chest pain, no fever"})

    assert response.status_code == 200
    assert response.json()["level"] == 2
    assert response.json()["negated_symptoms"] == ["fever"]


def test_model_failure_is_an_error_not_a_low_level(monkeypatch):
    def fail(text, issues=None):
        raise extraction.ExtractionError("down")

    monkeypatch.setattr(extraction, "extract_symptoms", fail)

    response = client.post("/triage", json={"text": "crushing chest pain"})

    assert response.status_code == 503
    assert "level" not in response.json()


def test_missing_api_key_is_unavailable(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    response = client.post("/triage", json={"text": "crushing chest pain"})

    assert response.status_code == 503


@pytest.mark.parametrize("text", ["", "x" * 2001])
def test_invalid_text_is_rejected(text):
    assert client.post("/triage", json={"text": text}).status_code == 422


def test_unreadable_audio_is_an_error_not_a_transcript():
    response = client.post("/transcribe", files={"file": ("a.wav", b"not audio")})

    assert response.status_code == 422
    assert "transcript" not in response.json()


def test_speech_service_outage(monkeypatch):
    def fail(self, audio, language):
        raise transcription.sr.RequestError("down")

    monkeypatch.setattr(
        transcription.sr.Recognizer, "recognize_google", fail, raising=False
    )
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 1600)

    response = client.post("/transcribe", files={"file": ("a.wav", buffer.getvalue())})

    assert response.status_code == 503
