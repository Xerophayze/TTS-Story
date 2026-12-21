import json
from pathlib import Path

import pytest

import app as backend
from src import api_access


REMOTE = {"base_url": "http://studio.test:5000", "environ_overrides": {"REMOTE_ADDR": "192.0.2.42"}}


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(backend, 'CONFIG_FILE', tmp_path / 'config.json')
    monkeypatch.setattr(backend, 'PROJECTS_FILE', tmp_path / 'projects.json')
    for option, value in dict(CONTAINER_MODE=False, CONTAINER_ADMIN_GATEWAY='', LAN_MODE=True,
                              LAN_PASSWORD='', LAN_PASSWORD_HASH='', PUBLIC_ORIGIN='').items():
        monkeypatch.setitem(backend.app.config, 'TTS_STORY_' + option, value)
    return backend.app.test_client()


def configure(client, action, **kwargs):
    return client.post('/api/security/network-api', json={"action": action, **kwargs})


def enable_key(client):
    result = configure(client, 'rotate_key')
    assert result.status_code == 200
    key = result.json['api_key']
    assert configure(client, 'save_mode', mode=api_access.KEY_REQUIRED).status_code == 200
    return {api_access.KEY_HEADER: key}


def test_keyless_default_and_endpoint_discovery(client):
    assert client.get('/api/system/status', **REMOTE).status_code == 200
    result = client.get('/api/endpoints', **REMOTE).json
    assert {'path': '/api/generate', 'methods': ['POST']} in result['endpoints']
    assert {'path': '/api/projects', 'methods': ['GET']} in result['endpoints']
    assert all(entry['path'].startswith('/api/') for entry in result['endpoints'])
    reference = client.get(result['guide_url'], **REMOTE)
    catalog = json.loads((Path(backend.app.root_path) / 'docs' / 'help' / 'manifest.json').read_text(encoding='utf-8'))
    entry = next(article for article in catalog['articles'] if article['id'] == 'api-reference')
    source = Path(backend.app.root_path) / 'docs' / 'help' / entry['file']
    assert reference.status_code == 200 and reference.data == source.read_bytes()


def test_unreadable_or_invalid_config_does_not_enable_network_access(client):
    backend.CONFIG_FILE.write_text('[]', encoding='utf-8')
    assert client.get('/api/system/status', **REMOTE).status_code == 401
    assert client.get('/api/system/status').status_code == 200


@pytest.mark.parametrize(('method', 'path'), [
    ('GET', '/api/system/status'), ('GET', '/api/endpoints'), ('GET', '/api/developer/guide'),
    ('GET', '/api/help/articles/api-reference'),
    ('GET', '/api/projects'), ('GET', '/api/library'), ('GET', '/api/engines/status'),
    ('GET', '/api/designed-voices'), ('POST', '/api/generate'),
    ('DELETE', '/api/projects/example'), ('GET', '/static/audio/qa-sample/output.mp3'),
    ('GET', '/static/samples/qa-sample.wav'),
])
def test_gate_applies_before_reads_and_writes(client, method, path):
    headers = enable_key(client)
    for credentials in ({}, {api_access.KEY_HEADER: 'not-a-valid-key'}):
        response = client.open(path, method=method, headers=credentials, **REMOTE)
        assert response.status_code == 401
        assert response.json['code'] == 'network_api_key_required'
        assert 'no-store' in response.headers['Cache-Control']
    assert client.get('/api/system/status', headers=headers, **REMOTE).status_code == 200
    assert client.get('/api/system/status').status_code == 200


def test_key_authenticates_normal_project_writes_and_audio(client, monkeypatch, tmp_path):
    headers = enable_key(client)
    project = {'id': 'api-demo', 'name': 'Example'}
    assert client.post('/api/projects', json={'project': project}, headers=headers, **REMOTE).status_code == 200
    result = client.get('/api/projects/api-demo', headers=headers, **REMOTE)
    assert result.json['project']['name'] == project['name']
    monkeypatch.setattr(backend.app, 'static_folder', str(tmp_path))
    audio = tmp_path / 'audio' / 'qa-sample'
    audio.mkdir(parents=True)
    (audio / 'sample.wav').write_bytes(b'test-audio')
    path = '/static/audio/qa-sample/sample.wav'
    result = client.get(path, headers=headers, **REMOTE)
    assert result.status_code == 200 and result.data == b'test-audio'
    assert 'no-store' in result.headers['Cache-Control']


def test_browser_unlock_and_key_rotation(client):
    headers = enable_key(client)
    assert b'Unlock TTS-Story' in client.get('/', **REMOTE).data
    assert client.get('/api/access/session', **REMOTE).json['authenticated'] is False
    remote_https = dict(REMOTE, base_url='https://studio.test')
    response = client.post('/api/access/session', data={'api_key': headers[api_access.KEY_HEADER]}, **remote_https)
    assert response.status_code == 303
    cookie = response.headers['Set-Cookie']
    assert all(flag in cookie for flag in ('HttpOnly', 'Secure', 'SameSite=Strict'))
    assert headers[api_access.KEY_HEADER] not in cookie
    assert client.get('/api/system/status', **remote_https).status_code == 200
    assert b'network-api-card' in client.get('/', **remote_https).data
    new_key = configure(client, 'rotate_key').json['api_key']
    assert client.get('/api/system/status', headers=headers, **remote_https).status_code == 401
    assert client.get('/api/system/status', **remote_https).status_code == 401
    assert client.get('/api/system/status', headers={api_access.KEY_HEADER: new_key}, **remote_https).status_code == 200
    assert new_key not in backend.CONFIG_FILE.read_text(encoding='utf-8')
    assert 'api_key' not in configure(client, 'status').json


def test_host_can_disable_key_enforcement_without_reconfiguring_lan(client):
    enable_key(client)
    mode = configure(client, 'save_mode', mode=api_access.TRUSTED_NETWORK)
    assert mode.status_code == 200 and mode.json['mode'] == api_access.TRUSTED_NETWORK
    assert client.get('/api/system/status', **REMOTE).status_code == 200


def test_api_key_is_not_administrator_authority(client):
    mode = api_access.KEY_REQUIRED
    assert configure(client, 'save_mode', mode=mode).status_code == 400
    backend.save_config({'gemini_api_key': 'private provider credential', 'remote_engine_management_enabled': True,
                         'remote_engine_management_token': 'local administrator credential'})
    headers = enable_key(client)
    status = client.post('/api/security/network-api', json={'action': 'status'}, headers=headers, **REMOTE)
    assert status.json['can_manage'] is False
    for path, data in [('/api/security/network-api', {'action': 'save_mode', 'mode': 'trusted_network'}),
                       ('/api/settings', {'gemini_api_key': 'replace'}),
                       ('/api/engines/install', {'engine': 'omnivoice'})]:
        assert client.post(path, json=data, headers=headers, **REMOTE).status_code == 403
    response = client.get('/api/settings', headers=headers, **REMOTE)
    assert response.json['settings']['gemini_api_key'] == ''
    assert api_access.HASH_SETTING not in response.json['settings']
    assert client.post('/api/settings', json={api_access.MODE_SETTING: 'trusted_network'}).status_code == 403
    admin = dict(headers, **{'X-TTS-Story-Admin-Token': 'local administrator credential'})
    assert client.post('/api/security/network-api', json={'action': 'status'}, headers=admin, **REMOTE).json['can_manage']
    assert json.loads(backend.CONFIG_FILE.read_text(encoding='utf-8'))[api_access.MODE_SETTING] == mode


def test_key_does_not_override_lan_password_or_origin(client, monkeypatch):
    headers = enable_key(client)
    monkeypatch.setitem(backend.app.config, 'TTS_STORY_LAN_PASSWORD', 'test password for basic auth')
    path = '/api/system/status'
    assert 'Basic' in client.get(path, headers=headers, **REMOTE).headers['WWW-Authenticate']
    basic = ('tts', 'test password for basic auth')
    assert client.get(path, auth=basic, **REMOTE).status_code == 401
    assert client.get(path, headers=headers, auth=basic, **REMOTE).status_code == 200
    assert client.get(path, headers=dict(headers, Origin='https://other.test'), auth=basic, **REMOTE).status_code == 403


def test_docker_host_and_network_clients_are_distinct(client, monkeypatch):
    headers = enable_key(client)
    config = backend.app.config
    monkeypatch.setitem(config, 'TTS_STORY_CONTAINER_MODE', True)
    monkeypatch.setitem(config, 'TTS_STORY_CONTAINER_ADMIN_GATEWAY', '172.20.0.1')
    bridge = {'environ_overrides': {'REMOTE_ADDR': '172.20.0.1'}, 'base_url': 'http://localhost:5001'}
    assert client.get('/api/system/status', **bridge).status_code == 200
    assert client.get('/healthz').status_code == 200
    monkeypatch.setitem(config, 'TTS_STORY_PUBLIC_ORIGIN', 'https://studio.test')
    proxied = dict(bridge, base_url='https://studio.test')
    assert client.get('/api/system/status', **proxied).status_code == 401
    assert client.get('/api/system/status', headers=headers, **proxied).status_code == 200
