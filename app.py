"""Streamlit dashboard. Talks to the FastAPI service in `triage/api.py`."""

import hashlib
import html
import json
import os
import time

import requests
import streamlit as st

from triage.simulator import random_patient

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
TIMEOUT_SECONDS = 100
PATIENT_ID = "PT-1029"  # Sample value: the prototype has no patient records.
STEPS = {
    "ingest": "1. Ingest",
    "extract": "2. Extract (Gemini)",
    "verify": "3. Verify",
    "assess": "4. Triage (rules)",
    "route": "5. Route",
}
DISPOSITIONS = {
    "emergency": "Emergency care",
    "standard": "Standard queue",
    "clinician_review": "Clinician review",
}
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


def clear_case() -> None:
    """The text changed, so it no longer belongs to the simulated patient."""
    clear_result()
    st.session_state.pop("patient", None)


def simulate_arrival() -> None:
    clear_result()
    previous = st.session_state.get("patient")
    patient = random_patient(previous.id if previous else None)
    st.session_state.patient = patient
    st.session_state.text = patient.text


def handle_recording(recording) -> None:
    """Transcribe each new recording once and put the text in the input box."""
    audio = recording.getvalue()
    digest = hashlib.sha256(audio).hexdigest()
    if st.session_state.get("audio_digest") == digest:
        return
    st.session_state.audio_digest = digest
    clear_case()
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


def render_steps(placeholder, states: dict[str, str]) -> None:
    boxes = "".join(
        f'<div class="step {states.get(key, "")}">{name}</div>'
        for key, name in STEPS.items()
    )
    placeholder.markdown(f'<div class="steps">{boxes}</div>', unsafe_allow_html=True)


def finished_states(result: dict) -> dict[str, str]:
    states = dict.fromkeys(STEPS, "done")
    if result["unresolved_issues"]:
        states["verify"] = "failed"
    return states


def stream_triage(text: str, steps, live_log) -> tuple[dict | None, str | None]:
    """Show each step as the API reports it. Returns (result, error)."""
    states = {"ingest": "done", "extract": "active"}
    render_steps(steps, states)
    log: list[str] = []
    try:
        with requests.post(
            f"{API_URL}/triage-stream",
            json={"text": text},
            stream=True,
            timeout=TIMEOUT_SECONDS,
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                event = json.loads(line)
                if "error" in event:
                    return None, event["error"]
                if "result" in event:
                    return event["result"], None
                log += event["log"]
                live_log.code("\n".join(log), language=None, wrap_lines=True)
                step = event["step"]
                if step == "extract":
                    states |= {"extract": "done", "verify": "active"}
                elif step == "verify" and event["issues"]:
                    # The next event is either a retry or the rules.
                    states |= {"extract": "active", "verify": "failed"}
                elif step == "verify":
                    states |= {"verify": "done", "assess": "active"}
                elif step == "assess":
                    states |= {"extract": "done", "assess": "done", "route": "active"}
                render_steps(steps, states)
    except (requests.RequestException, ValueError):
        pass
    return None, "The service did not respond. Assess the patient manually."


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
    if result["unresolved_issues"]:
        st.warning(
            "Unverified, assess manually: " + "; ".join(result["unresolved_issues"])
        )
    card("Routed to", DISPOSITIONS[result["disposition"]], "info")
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
patient = st.session_state.get("patient")
if patient:
    id_column.metric("Patient ID (simulated)", patient.id)
    id_column.caption(f"{patient.age} years, {patient.sex}, {patient.language}")
else:
    id_column.metric("Patient ID (sample)", PATIENT_ID)
status_box = status_column.empty()
department_column.metric("Department", "General ER")
st.divider()

intake, analysis = st.columns([1, 1.3], gap="large")

with intake:
    st.markdown("#### Patient Intake")
    st.button("Simulate patient arrival", on_click=simulate_arrival, width="stretch")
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
        on_change=clear_case,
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
            live_log = st.empty()
            start = time.time()
            body, error = stream_triage(text, steps, live_log)
            st.session_state.triage_latency = time.time() - start
            live_log.empty()
            st.session_state["error" if error else "result"] = error or body

    if "result" in st.session_state:
        result = st.session_state.result
        render_steps(steps, finished_states(result))
        show_result(result)
        if patient:
            expected, level = patient.expected_level, result["level"]
            st.caption(
                f"Simulated case: expected {expected or 'no level'}, "
                f"got {level or 'no level'} "
                f"({'match' if expected == level else 'mismatch'})."
            )
    elif "error" in st.session_state:
        render_steps(steps, {"ingest": "done", "extract": "failed"})
        st.error(st.session_state.error)
    else:
        render_steps(steps, {})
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
        "- Verification loop\n"
        "- CTAS rules\n"
        "- Google speech to text"
    )
