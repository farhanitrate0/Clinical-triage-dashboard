"""Streamlit interface. Talks to the FastAPI service in `triage/api.py`."""

import hashlib
import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
TIMEOUT_SECONDS = 100
BOXES = {1: st.error, 2: st.error, 3: st.warning, 4: st.info, None: st.warning}


def post(path: str, **kwargs) -> tuple[dict | None, str | None]:
    """Return (body, None) on success and (None, message) on any failure."""
    try:
        response = requests.post(f"{API_URL}{path}", timeout=TIMEOUT_SECONDS, **kwargs)
        if response.ok:
            return response.json(), None
        detail = response.json().get("detail")
    except (requests.RequestException, ValueError):
        detail = None
    if not isinstance(detail, str):
        detail = "The service did not respond. Assess the patient manually."
    return None, detail


def clear_result() -> None:
    st.session_state.pop("result", None)
    st.session_state.pop("error", None)


def handle_recording(recording) -> None:
    """Transcribe each new recording once and put the text in the input box."""
    audio = recording.getvalue()
    digest = hashlib.sha256(audio).hexdigest()
    if st.session_state.get("audio_digest") == digest:
        return
    st.session_state.audio_digest = digest
    clear_result()
    with st.spinner("Transcribing..."):
        body, error = post("/transcribe", files={"file": ("speech.wav", audio)})
    if error:
        st.error(error)
    else:
        st.session_state.text = body["transcript"]


def show_symptoms(title: str, symptoms: list[str]) -> None:
    with st.container(border=True):
        st.caption(title)
        st.text("\n".join(symptoms) if symptoms else "None reported")


def show_result(result: dict) -> None:
    level = result["level"]
    heading = f"CTAS {level}: {result['label']}" if level else "No level assigned"
    BOXES[level](f"**{heading}**\n\n{result['rationale']}")

    columns = st.columns(3)
    for column, title, key in zip(
        columns,
        ("Current", "Denied", "Past"),
        ("active_symptoms", "negated_symptoms", "past_symptoms"),
        strict=True,
    ):
        with column:
            show_symptoms(title, result[key])


st.set_page_config(page_title="Clinical Triage Dashboard", page_icon="⚕️")
st.title("Clinical Triage Dashboard")
st.caption("Suggests a CTAS urgency level from a description of symptoms.")
st.warning(
    "Research prototype, not a medical device. Do not enter real patient information."
)

recording = st.audio_input("Record symptoms (English)")
if recording:
    handle_recording(recording)

text = st.text_area(
    "Symptoms",
    key="text",
    max_chars=2000,
    placeholder="Example: crushing chest pain since this morning, no fever",
    on_change=clear_result,
)

if st.button("Run triage", type="primary"):
    clear_result()
    if not text.strip():
        st.session_state.error = "Describe the symptoms first."
    else:
        with st.spinner("Analysing..."):
            body, error = post("/triage", json={"text": text})
        st.session_state["error" if error else "result"] = error or body

if "error" in st.session_state:
    st.error(st.session_state.error)
if "result" in st.session_state:
    show_result(st.session_state.result)
