"""Streamlit dashboard. Talks to the FastAPI service in `triage/api.py`."""

import hashlib
import html
import os
import time

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
TIMEOUT_SECONDS = 100
PATIENT_ID = "PT-1029"  # Sample value: the prototype has no patient records.
STEPS = ("1. Ingest", "2. Extract (Gemini)", "3. Triage (rules)")
LEVEL_COLOURS = {
    1: "#7f1d1d",
    2: "#dc2626",
    3: "#c2410c",
    4: "#1d4ed8",
    None: "#475569",
}

CSS = """
<style>
    .block-container { max-width: 1250px; padding-top: 3rem; }
    footer { visibility: hidden; }
    .steps { display: flex; gap: 6px; margin-bottom: 16px; }
    .step {
        flex: 1; padding: 8px; border-radius: 4px; text-align: center;
        font-weight: 700; font-size: 0.8rem;
        background: #e2e8f0; color: #475569;
    }
    .step.active { background: #228be6; color: #fff; }
    .step.done { background: #2b8a3e; color: #fff; }
    .step.failed { background: #c92a2a; color: #fff; }
    .alert {
        border-radius: 6px; padding: 16px 20px; margin-bottom: 15px;
        text-align: center; color: #fff;
    }
    .alert-title {
        font-size: 0.9rem; font-weight: 700; letter-spacing: 1px;
        text-transform: uppercase;
    }
    .alert-score { font-size: 1.8rem; font-weight: 900; }
    .card {
        padding: 15px; border-radius: 4px; margin-bottom: 12px;
        border-left: 5px solid #ced4da; background: #e9ecef; color: #495057;
    }
    .card.critical {
        border-color: #fa5252; background: #fff0f0; color: #c92a2a;
    }
    .card.info { border-color: #228be6; background: #e7f5ff; color: #1864ab; }
    .card-header {
        font-weight: 700; font-size: 0.85rem; letter-spacing: 0.5px;
        text-transform: uppercase; margin-bottom: 4px;
    }
</style>
"""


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
        start = time.time()
        body, error = post("/transcribe", files={"file": ("speech.wav", audio)})
        st.session_state.audio_latency = time.time() - start
    if error:
        st.error(error)
    else:
        st.session_state.text = body["transcript"]


def heading(level: int | None, label: str) -> str:
    return f"Level {level} - {label}" if level else "No level assigned"


def render_steps(placeholder, states: tuple[str, str, str]) -> None:
    boxes = "".join(
        f'<div class="step {state}">{name}</div>'
        for name, state in zip(STEPS, states, strict=True)
    )
    placeholder.markdown(f'<div class="steps">{boxes}</div>', unsafe_allow_html=True)


def card(title: str, body: str, style: str = "") -> None:
    st.markdown(
        f'<div class="card {style}"><div class="card-header">{title}</div>'
        f"{html.escape(body)}</div>",
        unsafe_allow_html=True,
    )


def show_result(result: dict) -> None:
    level = result["level"]
    st.markdown(
        f'<div class="alert" style="background:{LEVEL_COLOURS[level]}">'
        '<div class="alert-title">Recommended CTAS score</div>'
        f'<div class="alert-score">{heading(level, result["label"])}</div></div>',
        unsafe_allow_html=True,
    )
    for title, key, style in (
        ("Active symptoms detected", "active_symptoms", "critical"),
        ("Negated conditions", "negated_symptoms", ""),
        ("Historical context", "past_symptoms", ""),
    ):
        card(title, ", ".join(result[key]).title() or "None reported", style)
    card("Clinical remarks", result["rationale"], "info")
    with st.expander("Processing log: how this level was chosen", expanded=True):
        st.code("\n".join(result["trace"]), language=None, wrap_lines=True)
    with st.expander("View raw pipeline output (JSON)"):
        st.json(result)


st.set_page_config(
    page_title="Clinical Triage Dashboard",
    page_icon="⚕️",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(CSS, unsafe_allow_html=True)

st.markdown("## Patient Triage Dashboard")
st.caption("Prototype interface for CTAS triage automation")
st.warning(
    "Research prototype, not a medical device. Do not enter real patient information."
)

id_column, status_column, department_column = st.columns([1, 1.5, 1])
id_column.metric("Patient ID (sample)", PATIENT_ID)
status_box = status_column.empty()
department_column.metric("Department", "General ER")
st.divider()

intake, analysis = st.columns([1, 1.3], gap="large")

with intake:
    st.markdown("#### Patient Intake")
    mode = st.radio(
        "Presentation format",
        ["Voice Recording", "Text Presentation"],
        horizontal=True,
    )
    if mode == "Voice Recording":
        recording = st.audio_input("Record symptoms (English)")
        if recording:
            handle_recording(recording)
    text = st.text_area(
        "Symptom presentation",
        key="text",
        height=120,
        max_chars=2000,
        placeholder="E.g. 55-year-old male, crushing chest pain radiating to the jaw",
        on_change=clear_result,
    )
    run = st.button("Run Triage Analysis", type="primary", width="stretch")

with analysis:
    st.markdown("#### AI Clinical Extraction")
    steps = st.empty()

    if run:
        clear_result()
        if not text.strip():
            st.warning("Please provide symptom input before analyzing.")
        else:
            render_steps(steps, ("done", "active", ""))
            with st.spinner("Analysing..."):
                start = time.time()
                body, error = post("/triage", json={"text": text})
                st.session_state.triage_latency = time.time() - start
            st.session_state["error" if error else "result"] = error or body

    if "result" in st.session_state:
        render_steps(steps, ("done", "done", "done"))
        show_result(st.session_state.result)
    elif "error" in st.session_state:
        render_steps(steps, ("done", "failed", ""))
        st.error(st.session_state.error)
    else:
        render_steps(steps, ("", "", ""))
        st.caption("Awaiting input. The result will appear here.")

if "result" in st.session_state:
    result = st.session_state.result
    status = heading(result["level"], result["label"])
elif "error" in st.session_state:
    status = "Assess manually"
else:
    status = "Awaiting Intake"
status_box.metric("Priority Status", status)

with st.sidebar:
    st.markdown("### System Telemetry")
    for label, key in (
        ("Transcription time", "audio_latency"),
        ("Triage time", "triage_latency"),
    ):
        seconds = st.session_state.get(key)
        st.metric(label, "-" if seconds is None else f"{seconds:.2f} s")
    st.divider()
    st.markdown(
        "**Modules**\n\n"
        "- FastAPI backend\n"
        "- LangGraph pipeline\n"
        "- Gemini symptom extraction\n"
        "- CTAS rules\n"
        "- Google speech to text"
    )
