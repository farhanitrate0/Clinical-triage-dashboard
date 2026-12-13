"""Speech to text for WAV recordings, using Google's speech recognition service."""

import io

import speech_recognition as sr


class UnclearAudioError(ValueError):
    """The recording is unreadable or contains no recognisable speech."""


class SpeechServiceError(RuntimeError):
    """The speech recognition service could not be reached."""


def transcribe(wav_bytes: bytes) -> str:
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(io.BytesIO(wav_bytes)) as source:
            audio = recognizer.record(source)
        return recognizer.recognize_google(audio, language="en-US")
    except (ValueError, sr.UnknownValueError) as error:
        raise UnclearAudioError("Speech was not recognised") from error
    except sr.RequestError as error:
        raise SpeechServiceError("Speech service unavailable") from error
