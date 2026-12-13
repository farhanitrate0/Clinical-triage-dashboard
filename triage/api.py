"""FastAPI service. Failures are reported as errors, never as a triage result."""

import json
import logging
from collections.abc import Iterator

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from triage.extraction import ExtractionError
from triage.pipeline import run_triage, stream_triage
from triage.schemas import TriageRequest, TriageResult
from triage.transcription import SpeechServiceError, UnclearAudioError, transcribe

load_dotenv()
logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("triage").setLevel(logging.INFO)

MAX_AUDIO_BYTES = 10 * 1024 * 1024
UNAVAILABLE = "Triage unavailable. Assess the patient manually."

app = FastAPI(title="Clinical Triage API", version="1.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/triage")
def triage(request: TriageRequest) -> TriageResult:
    try:
        return run_triage(request.text)
    except ExtractionError as error:
        raise HTTPException(status_code=503, detail=UNAVAILABLE) from error


@app.post("/triage-stream")
def triage_stream(request: TriageRequest) -> StreamingResponse:
    """One JSON object per line: each finished step, then the result or an error."""

    def lines() -> Iterator[str]:
        try:
            for event in stream_triage(request.text):
                if "result" in event:
                    event = {"result": event["result"].model_dump()}
                yield json.dumps(event) + "\n"
        except ExtractionError:
            yield json.dumps({"error": UNAVAILABLE}) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson")


@app.post("/transcribe")
def transcribe_audio(file: UploadFile = File(...)) -> dict[str, str]:
    audio = file.file.read(MAX_AUDIO_BYTES + 1)
    if len(audio) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Recording is too long.")
    try:
        return {"transcript": transcribe(audio)}
    except UnclearAudioError as error:
        detail = "Speech was not recognised. Record again or type the symptoms."
        raise HTTPException(status_code=422, detail=detail) from error
    except SpeechServiceError as error:
        detail = "Speech service unavailable. Type the symptoms instead."
        raise HTTPException(status_code=503, detail=detail) from error
