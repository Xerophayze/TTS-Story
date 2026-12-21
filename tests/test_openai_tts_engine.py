from __future__ import annotations

import io
import base64
import json
import wave
from contextlib import contextmanager

import pytest

from src.engines.openai_tts_engine import OpenAITTSEngine, OpenAITTSError
from src.engines.openai_realtime import REALTIME_MODEL


def _wav_bytes(rate: int = 24000) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\x00\x00" * 240)
    return output.getvalue()


class FakeResponse:
    def __init__(self, status=200, content=None, text="", headers=None):
        self.status_code = status
        self.content = _wav_bytes() if content is None else content
        self.text = text
        self.headers = headers or {}


def _converter(payload, **kwargs):
    assert payload[:4] == b"RIFF"
    assert kwargs == {"input_format": "wav", "sample_rate": None, "channels": 1}
    return payload


def test_official_speech_request_uses_voice_speed_and_instructions():
    calls = []

    def request(method, url, **kwargs):
        calls.append((method, url, kwargs))
        return FakeResponse()

    engine = OpenAITTSEngine(
        api_key="secret",
        default_voice="coral",
        instructions="Speak warmly.",
        request_func=request,
        audio_converter=_converter,
    )
    assert engine.generate_audio("Hello", speed=0.72)[:4] == b"RIFF"
    method, url, kwargs = calls[-1]
    assert method == "POST"
    assert url == "https://api.openai.com/v1/audio/speech"
    assert kwargs["headers"]["Authorization"] == "Bearer secret"
    assert kwargs["json"] == {
        "model": "gpt-4o-mini-tts",
        "input": "Hello",
        "voice": "coral",
        "response_format": "wav",
        "speed": 0.72,
        "instructions": "Speak warmly.",
    }


def test_custom_full_endpoint_and_custom_voice_object_need_no_key():
    calls = []
    engine = OpenAITTSEngine(
        base_url="http://localhost:8080/v1/audio/speech",
        default_voice="voice_123",
        request_func=lambda method, url, **kwargs: calls.append((method, url, kwargs)) or FakeResponse(),
        audio_converter=_converter,
    )
    engine.generate_audio("Hello")
    assert calls[0][1] == "http://localhost:8080/v1/audio/speech"
    assert "Authorization" not in calls[0][2]["headers"]
    assert calls[0][2]["json"]["voice"] == {"id": "voice_123"}


def test_error_is_actionable():
    engine = OpenAITTSEngine(
        api_key="bad",
        request_func=lambda *args, **kwargs: FakeResponse(status=401),
        audio_converter=_converter,
    )
    with pytest.raises(OpenAITTSError, match="API key"):
        engine.generate_audio("Hello")


def test_compatible_endpoint_keeps_same_rest_contract_even_with_realtime_named_model():
    calls = []
    engine = OpenAITTSEngine(base_url="http://localhost:8080/v1", model_id=REALTIME_MODEL,
                             instructions="Warmly.", audio_converter=_converter,
                             request_func=lambda *args, **kwargs: calls.append((args, kwargs)) or FakeResponse())
    engine.generate_audio("Hello")
    assert calls[0][0] == ('POST', 'http://localhost:8080/v1/audio/speech')
    assert calls[0][1]['json']['instructions'] == 'Warmly.'


@pytest.fixture
def fake_realtime(monkeypatch):
    from websockets.sync import client
    sent = []
    connection = []

    def install(events):
        queued = iter(events)

        class Socket:
            def recv(self, *, timeout):
                assert timeout > 0
                event = next(queued)
                if isinstance(event, Exception):
                    raise event
                return json.dumps(event)

            def send(self, payload):
                sent.append(json.loads(payload))

        @contextmanager
        def connect(url, **kwargs):
            connection.append((url, kwargs))
            yield Socket()

        monkeypatch.setattr(client, 'connect', connect)

    return install, sent, connection


def _stream(status, transcript, pcm=b'\x01\x00' * 120):
    return [{'type': 'session.created'}, {'type': 'session.updated'},
            {'type': 'response.output_audio.delta', 'delta': base64.b64encode(pcm).decode()},
            {'type': 'response.done', 'response': {'status': status, 'output': [{'content': [
                {'type': 'output_audio', 'transcript': transcript},
            ]}]}}]


def test_realtime_renders_completed_literal_chunks_as_wav(fake_realtime):
    install, sent, connection = fake_realtime
    install(_stream('completed', 'Don’t close the bright door.'))
    engine = OpenAITTSEngine(api_key='test-only', model_id=REALTIME_MODEL, default_voice='voice_test',
                             instructions='Speak calmly.', request_func=lambda *a, **kw: pytest.fail('Unexpected REST call'))
    audio = engine.generate_audio("Don't close the bright door!", speed=0.95)
    with wave.open(io.BytesIO(audio), 'rb') as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) == (1, 2, 24000, 120)
    assert connection[0][0] == f'wss://api.openai.com/v1/realtime?model={REALTIME_MODEL}'
    assert connection[0][1]['additional_headers'] == {'Authorization': 'Bearer test-only'}
    assert sent[0]['session']['audio']['output']['voice'] == {'id': 'voice_test'}
    assert sent[0]['session']['audio']['output']['speed'] == 0.95
    assert sent[0]['session']['instructions'].endswith('Delivery guidance: Speak calmly.')
    assert sent[1]['response']['input'][0]['content'][0]['text'] == "Don't close the bright door!"


@pytest.mark.parametrize(('events','match'), [
    (_stream('completed', 'Sure, here it is. Close the door.'), 'did not match'),
    (_stream('incomplete', 'Close the door.'), 'did not finish'),
    (_stream('completed', 'Close the door.', pcm=b''), 'playable PCM'),
    ([{'type': 'session.updated'}, TimeoutError()], 'timed out'),
])
def test_realtime_rejects_changed_or_incomplete_audio(fake_realtime, events, match):
    install, _, _ = fake_realtime
    install(events)
    with pytest.raises(OpenAITTSError, match=match):
        OpenAITTSEngine(api_key='test-only', model_id=REALTIME_MODEL).generate_audio('Close the door.')
