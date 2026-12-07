"""Verify catalog routes with draft credentials, without provider writes."""
import ast
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from flask import Flask, jsonify, request

from src.engines.gemini_tts_engine import GEMINI_TTS_MODELS, GEMINI_TTS_VOICES
from src.engines.openai_realtime import REALTIME_MODEL
from src.engines.openai_tts_engine import (
    DEFAULT_OPENAI_TTS_BASE_URL, DEFAULT_OPENAI_TTS_MODEL, OPENAI_TTS_MODELS,
    is_official_openai_tts, openai_tts_presets,
)


@pytest.fixture
def catalog_client(monkeypatch):
    config = {'gemini_tts_api_key': 'saved-google', 'openai_tts_api_key': 'saved-openai'}
    saved = config.copy()
    calls = []
    app = Flask(__name__)
    classes = [n for n in ast.parse(Path('app.py').read_text(encoding='utf-8')).body
               if isinstance(n, ast.FunctionDef) and n.name in {
                   '_gemini_tts_voices', 'gemini_tts_catalog', '_check_gemini_tts_models',
                   'gemini_tts_test', 'get_openai_tts_catalog', 'get_elevenlabs_catalog',
               }]

    class VoiceLibrary:
        def __init__(self, key):
            self.key = key

        def list(self):
            calls.append(('list', self.key))
            return [{'id': f'voice_{self.key}', 'display_name': 'Test'}]

    monkeypatch.setattr(requests, 'get', lambda *args, **kwargs: pytest.fail('Unexpected network call'))
    scope = dict(globals(), app=app, load_config=lambda: config, GeminiVoiceLibrary=VoiceLibrary,
                 DEFAULT_ELEVENLABS_BASE_URL='https://api.elevenlabs.io',
                 is_gemini_voice=lambda value: value.startswith('voice_'))
    exec(compile(ast.Module(body=classes, type_ignores=[]), 'app.py', 'exec'), scope)
    yield app.test_client(), calls
    assert config == saved


def test_gemini_draft_access_and_saved_voices_stay_separate(catalog_client, monkeypatch):
    client, calls = catalog_client

    def metadata(url, *, headers, timeout, allow_redirects):
        assert headers == {'x-goog-api-key': 'draft-google'}
        assert allow_redirects is False
        return SimpleNamespace(status_code=403 if url.endswith('lite-tts') else 200)

    monkeypatch.setattr(requests, 'get', metadata)
    draft = client.post('/api/gemini-tts/catalog', json={'api_key': 'draft-google'})
    assert draft.status_code == 200
    assert len(draft.json['models']) == 2 and sum(m['available'] for m in draft.json['models']) == 1
    assert len(draft.json['voices']) == len(GEMINI_TTS_VOICES) + 1
    assert draft.json['voices'][-1]['short_name'] == 'voice_draft-google'
    assert 'HTTP 403' in draft.json['warnings'][0]
    saved = client.get('/api/gemini-tts/catalog')
    assert saved.json['voices'][-1]['short_name'] == 'voice_saved-google'
    assert calls == [('list', 'draft-google'), ('list', 'saved-google')]


def test_gemini_reports_metadata_failure_without_listing_voices(catalog_client, monkeypatch):
    client, calls = catalog_client
    monkeypatch.setattr(requests, 'get', lambda *a, **kw: SimpleNamespace(status_code=401))
    response = client.post('/api/gemini-tts/catalog', json={'api_key': 'bad'})
    assert response.status_code == 400 and '401' in response.json['error']
    assert not calls


def test_openai_filters_models_and_uses_realtime_presets(catalog_client, monkeypatch):
    client, _ = catalog_client

    def models(url, *, headers, timeout, allow_redirects):
        assert url == 'https://api.openai.com/v1/models'
        assert headers == {'Authorization': 'Bearer draft-openai'}
        assert not allow_redirects
        return SimpleNamespace(status_code=200, json=lambda: {'data': [{'id': m} for m in
                               [REALTIME_MODEL, 'gpt-4o-mini-tts', 'unrelated-chat-model']]})

    monkeypatch.setattr(requests, 'get', models)
    response = client.post('/api/openai-tts/catalog', json={
        'api_key': 'draft-openai', 'model': REALTIME_MODEL, 'custom_voices': 'voice_valid, incompatible-name',
    })
    assert response.status_code == 200 and response.json['verified']
    assert [m['model_id'] for m in response.json['models']] == [REALTIME_MODEL, 'gpt-4o-mini-tts']
    voices = {v['voice_id'] for v in response.json['voices']}
    assert 'marin' in voices and 'voice_valid' in voices and 'onyx' not in voices and 'incompatible-name' not in voices
    assert not client.get('/api/openai-tts/catalog').json['verified']


def test_openai_and_elevenlabs_do_not_fall_back_to_saved_key_for_blank_draft(catalog_client):
    client, _ = catalog_client
    for provider in ('openai-tts', 'elevenlabs'):
        response = client.post(f'/api/{provider}/catalog', json={'api_key': ''})
        assert response.status_code == 400 and 'API key' in response.json['error']


def test_compatible_url_does_not_send_credentials_or_discover_unsupported_models(catalog_client):
    client, _ = catalog_client
    response = client.post('/api/openai-tts/catalog', json={
        'base_url': 'https://api.openai.com.example.invalid/v1', 'api_key': 'private',
        'model': 'my-provider-model', 'custom_voices': 'my-provider-voice',
    })
    assert response.status_code == 200 and not response.json['verified']
    assert response.json['models'][0]['model_id'] == 'my-provider-model'
    assert 'No request was sent' in response.json['warnings'][0]
    assert 'my-provider-voice' in {v['voice_id'] for v in response.json['voices']}
