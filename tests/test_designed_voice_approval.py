import base64
import io
import wave

import pytest

import app as backend


@pytest.fixture
def voices(monkeypatch, tmp_path):
    monkeypatch.setattr(backend, 'CHATTERBOX_VOICE_REGISTRY', tmp_path / 'voice-registry.json')
    monkeypatch.setattr(backend, 'VOICE_PROMPT_DIR', tmp_path)
    monkeypatch.setattr(backend, 'CONFIG_FILE', tmp_path / 'config.json')
    monkeypatch.setattr(backend, '_set_voice_prompt_transcript', lambda *args: None)
    with io.BytesIO() as buffer:
        with wave.open(buffer, 'wb') as wav:
            wav.setparams((1, 2, 24000, 0, 'NONE', 'not compressed'))
            wav.writeframes(b'\0\0' * (24000 * 8))
        audio = buffer.getvalue()
    voice = backend._save_voice_design_payload({
        'name': 'Demo audition', 'text': 'Short demo.', 'engine': 'qwen3_voice_design',
        'audio_base64': base64.b64encode(audio).decode(), 'cleanup_applied': True,
    })
    entries = backend._load_chatterbox_voice_entries()
    entries += [
        {'id': 'local-upload', 'file_name': voice['file_name'], 'name': 'Local upload'},
        {'id': 'unavailable', 'file_name': 'missing.wav', 'voice_design': {'engine': 'qwen3_voice_design'}},
        {'id': 'breeze-design', 'file_name': voice['file_name'], 'voice_design': {'engine': 'breeze_tts_2_voice_design'}},
    ]
    backend._save_chatterbox_voice_entries(entries)
    return backend.app.test_client(), voice, tmp_path


def test_designed_audition_approval_lifecycle(voices):
    client, saved, directory = voices
    code = saved['voice_code']
    base = f'/api/designed-voices/{code}'
    sample = directory / saved['file_name']
    assert client.get('/api/designed-voices').json['voices'] == []
    pending = client.get('/api/designed-voices?status=pending').json['voices']
    assert {voice['voice_code'] for voice in pending} == {code, 'designed_unavailable'}
    assert client.get(base).json['voice']['approval_status'] == 'pending'
    result = client.get(base + '/sample')
    assert result.mimetype == 'audio/wav' and result.data == sample.read_bytes()
    result.close()
    assert client.post(f'/api/custom-voices/{code}/approve').json['voice']['approval_status'] == 'approved'
    assert client.get('/api/designed-voices').json['voices'][0]['voice_code'] == code
    assert client.post(base + '/reject').json['voice']['archived'] is True
    assert client.get('/api/designed-voices').json['voices'] == []
    assert sample.exists()
    assert client.post(base + '/approve').json['voice']['archived'] is False
    for invalid in ('unavailable', 'local-upload', 'breeze-design', 'unknown'):
        assert client.get(f'/api/designed-voices/{invalid}/sample').status_code == 404
        assert client.post(f'/api/designed-voices/{invalid}/approve').status_code == 404


def test_preview_uses_approved_reference_with_a_local_engine(voices, monkeypatch):
    client, saved, _ = voices
    code = saved['voice_code']
    prompts = []

    class Engine:
        def generate_audio(self, *, audio_prompt_path, **kwargs):
            prompts.append(audio_prompt_path)
            return b'test audio'

    monkeypatch.setattr(backend, 'get_tts_engine', lambda *args, **kwargs: Engine())
    body = {'text': 'Test line', 'tts_engine': 'qwen3_clone', 'voice': code}
    assert client.post('/api/preview', json=body).status_code == 400
    assert client.post(f'/api/designed-voices/{code}/approve').status_code == 200
    assert client.post('/api/preview', json=body).status_code == 200
    assert prompts == [saved['file_name']]
    assert client.post('/api/preview', json={**body, 'tts_engine': 'kokoro'}).status_code == 400
    assert client.post('/api/preview', json={**body, 'audio_prompt_path': 'another.wav'}).status_code == 400
    assert client.post(f'/api/designed-voices/{code}/reject').status_code == 200
    assert client.post('/api/preview', json=body).status_code == 400
    assert prompts == [saved['file_name']]
