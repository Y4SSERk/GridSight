"""Speech-to-text for spoken questions (web composer microphone, Telegram voice messages).

A recording becomes text once, before the workflow: the transcript is then an ordinary
question, so the safety guard, citations, quotas and audit apply to it unchanged. Audio is
transcribed locally (faster-whisper, CPU) and is never stored or sent to another service.
"""

from __future__ import annotations

import io
import logging
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Protocol

from gridsight.config import Settings, get_settings
from gridsight.inference import QUERY_DEADLINE, model_slot

logger = logging.getLogger(__name__)

# ~4 min of 16 kHz mono WAV (the web recorder), far more as Opus (Telegram).
MAX_AUDIO_BYTES = 8 * 1024 * 1024

# Bias the decoder towards the domain's spelling (never part of the output). One per language:
# a mixed prompt pulls French spellings into English speech ("photovoltaïque string").
_VOCABULARY = {
    "en": "Photovoltaic maintenance: inverter, string, combiner box, MPPT, IV curve, "
    "electroluminescence, thermography, hotspot, PID, bypass diode, tracker, SCADA.",
    "fr": "Maintenance photovoltaïque : onduleur, chaîne, boîte de jonction, MPPT, courbe IV, "
    "électroluminescence, thermographie, point chaud, PID, diode bypass, tracker, SCADA.",
}
# Greedy decoding: on CPU it is BEAM_SIZE times cheaper than beam search, at the same
# accuracy on short, clear questions (measured on synthesized PV questions).
_BEAM_SIZE = 1


class AudioRejectedError(ValueError):
    """The recording cannot be transcribed: unreadable, too long, or no speech in it."""


@dataclass(frozen=True)
class Transcript:
    text: str
    language: str
    duration_seconds: float


class SpeechTranscriber(Protocol):
    def transcribe(self, audio: bytes) -> Transcript: ...


class WhisperTranscriber:
    """faster-whisper on CPU (int8), loaded on first use under the shared model lock."""

    def __init__(self, model: str, revision: str, max_seconds: int, language: str = "") -> None:
        self.model_name = model
        self.revision = revision or None
        self.max_seconds = max_seconds
        self.language = language or None  # None: Whisper detects it
        self._model: Any = None

    def transcribe(self, audio: bytes) -> Transcript:
        if not audio:
            raise AudioRejectedError("The recording is empty")
        if len(audio) > MAX_AUDIO_BYTES:
            raise AudioRejectedError("The recording is too large")
        # Checked before decoding: decoded audio takes ~230 MB of RAM per hour.
        duration = _probe_duration(audio)
        if duration > self.max_seconds:
            raise AudioRejectedError(f"Recordings are limited to {self.max_seconds} seconds")
        from faster_whisper import decode_audio

        try:
            samples = decode_audio(io.BytesIO(audio))
        except _decode_errors() as exc:
            raise AudioRejectedError("The recording could not be decoded") from exc
        with model_slot():
            model = self._load()
            # The language is known before decoding, so the vocabulary prompt can match it.
            language = self.language or model.detect_language(samples)[0]
            segments, info = model.transcribe(
                samples,
                language=language,
                beam_size=_BEAM_SIZE,
                vad_filter=True,  # skips silence, where Whisper tends to invent text
                initial_prompt=_VOCABULARY.get(language),
                condition_on_previous_text=False,
            )
            text = " ".join(segment.text.strip() for segment in segments).strip()
        if not text:
            raise AudioRejectedError("No speech was recognised in the recording")
        return Transcript(text, language, round(float(info.duration), 1))

    def _load(self) -> Any:
        if self._model is None:
            from faster_whisper import WhisperModel

            logger.info("Loading speech model %s", self.model_name)
            self._model = WhisperModel(
                self.model_name, device="cpu", compute_type="int8", revision=self.revision
            )
        return self._model


def _decode_errors() -> tuple[type[Exception], ...]:
    import av

    return (av.FFmpegError, ValueError)


def _probe_duration(audio: bytes) -> float:
    """The recording's length in seconds, read from its container without decoding it."""
    import av

    try:
        with av.open(io.BytesIO(audio), mode="r") as container:
            if container.duration is not None:
                return float(container.duration / av.time_base)
            stream = next(iter(container.streams.audio), None)
            if stream is not None and stream.duration is not None and stream.time_base:
                return float(stream.duration * stream.time_base)
    except _decode_errors() as exc:
        raise AudioRejectedError("The recording could not be decoded") from exc
    raise AudioRejectedError("The recording's length could not be read")


@lru_cache(maxsize=2)
def _shared(model: str, revision: str, max_seconds: int, language: str) -> WhisperTranscriber:
    return WhisperTranscriber(model, revision, max_seconds, language)


def get_speech_transcriber(settings: Settings | None = None) -> SpeechTranscriber:
    """The process-wide transcriber for the configured model (loaded lazily, never simulated)."""
    cfg = settings or get_settings()
    return _shared(
        cfg.speech_model, cfg.speech_model_revision, cfg.speech_max_seconds, cfg.speech_language
    )


def transcribe_before(settings: Settings, audio: bytes) -> Transcript:
    """Transcribe, waiting for the model lock no longer than a question would.

    Raises `AudioRejectedError` for an unusable recording and `ModelBusyError` when the
    models stay busy past QUERY_TIMEOUT_SECONDS.
    """
    token = QUERY_DEADLINE.set(time.monotonic() + settings.query_timeout_seconds)
    try:
        return get_speech_transcriber(settings).transcribe(audio)
    finally:
        QUERY_DEADLINE.reset(token)
