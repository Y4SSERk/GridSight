"""Spoken questions: the transcriber's input checks and the /transcribe route."""

from __future__ import annotations

import io
import wave
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch
from uuid import UUID

import pytest

from gridsight.config import Settings
from gridsight.inference import ModelBusyError
from gridsight.security.auth import AuthError, Principal
from gridsight.speech import MAX_AUDIO_BYTES, AudioRejectedError, WhisperTranscriber

if TYPE_CHECKING:
    from collections.abc import Iterator

    from fastapi.testclient import TestClient

pytestmark = pytest.mark.unit

USER = Principal(
    user_id=UUID("a0000000-0000-0000-0000-000000000002"),
    username="tech-02",
    role="technician",
    access_groups=["default"],
    equipment_permissions={},
)
SESSION = {"Authorization": "Bearer good"}


def _silence(seconds: int, rate: int = 8000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\0\0" * rate * seconds)
    return buf.getvalue()


# ----------------------------------------------------------------------------- transcriber


@pytest.mark.parametrize(
    ("audio", "reason"),
    [
        (b"", "empty"),
        (b"0" * (MAX_AUDIO_BYTES + 1), "too large"),
        (b"%PDF-1.7 not audio", "could not be decoded"),
        (_silence(121), "limited to 120 seconds"),
    ],
)
def test_unusable_recording_is_refused_before_the_model_loads(audio: bytes, reason: str) -> None:
    transcriber = WhisperTranscriber("unused/model", "", max_seconds=120)
    with pytest.raises(AudioRejectedError, match=reason):
        transcriber.transcribe(audio)
    assert transcriber._model is None  # no weights loaded for a recording that cannot be used


def test_speech_language_is_a_language_code() -> None:
    assert Settings(speech_language="fr").speech_language == "fr"
    with pytest.raises(ValueError, match="speech_language"):
        Settings(speech_language="french")


# ----------------------------------------------------------------------------- /transcribe


@pytest.fixture
def client() -> Iterator[TestClient]:
    from fastapi.testclient import TestClient

    from gridsight.api.app import app
    from gridsight.application import Services

    services = MagicMock(spec=Services)
    services.auth = MagicMock()
    services.auth.authenticate.side_effect = lambda tok: (
        USER if tok == "good" else (_ for _ in ()).throw(AuthError("bad"))
    )
    services.postgres = MagicMock()
    services.orchestrator = MagicMock()
    services.settings = Settings()
    app.state.services = services
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        del app.state.services


def _post(client: TestClient, audio: bytes, content_type: str = "audio/ogg") -> tuple[int, dict]:  # type: ignore[type-arg]
    files = {"audio": ("q.ogg", audio, content_type)}
    resp = client.post("/transcribe", headers=SESSION, files=files)
    return resp.status_code, resp.json()


def test_transcribe_returns_the_text_for_the_user_to_check(client: TestClient) -> None:
    status, body = _post(client, b"SPEECH:How do I test a bypass diode?")
    assert status == 200
    assert body == {
        "text": "How do I test a bypass diode?",
        "language": "en",
        "duration_seconds": 3.0,
    }
    assert client.post("/transcribe", files={"audio": ("q.ogg", b"x")}).status_code == 401


def test_transcribe_refuses_other_files_and_oversized_recordings(client: TestClient) -> None:
    assert _post(client, b"\x89PNG", "image/png")[0] == 415
    assert _post(client, b"0" * (MAX_AUDIO_BYTES + 1))[0] == 413


def test_transcribe_explains_an_unusable_recording(client: TestClient) -> None:
    status, body = _post(client, b"wind noise")
    assert status == 422
    assert "No speech" in body["detail"]


def test_transcribe_sheds_load_when_the_models_stay_busy(client: TestClient) -> None:
    with patch("gridsight.speech.transcribe_before", side_effect=ModelBusyError("busy")):
        status, _ = _post(client, b"SPEECH:hello")
    assert status == 503
