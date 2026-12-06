"""Check container-only network defaults without changing the native listener."""

import pytest

import app as app_module


@pytest.fixture(autouse=True)
def preserve_runtime_config(monkeypatch):
    for key in ('CONTAINER_MODE', 'LAN_MODE', 'LAN_PASSWORD', 'LAN_PASSWORD_HASH', 'PUBLIC_ORIGIN'):
        name = f'TTS_STORY_{key}'
        monkeypatch.setitem(app_module.app.config, name, app_module.app.config[name])


def test_container_bridge_and_native_defaults_are_separate():
    client = app_module.app.test_client()
    bridge = {'REMOTE_ADDR': '172.20.0.1'}
    assert app_module._configure_network_access([], {}) == '127.0.0.1'
    assert client.get('/api/system/status', environ_base=bridge).status_code == 403

    assert app_module._configure_network_access([], {'TTS_STORY_CONTAINER': '1'},
                                                saved_config={'lan_access_enabled': True}) == '0.0.0.0'
    headers = {'Host': '127.0.0.1:5001', 'Origin': 'http://127.0.0.1:5001'}
    assert client.get('/api/system/status', environ_base=bridge, headers=headers).status_code == 200
    assert client.get('/api/security/lan', headers=headers).json['container_managed'] is True
    assert client.post('/api/security/lan', json={'enabled': True}, headers=headers).status_code == 403
    with app_module.app.test_request_context('/', environ_base={'REMOTE_ADDR': '127.0.0.1'}):
        assert app_module._is_local_management_request() is False


def test_container_allows_only_configured_proxy_origin():
    app_module._configure_network_access([], {'TTS_STORY_CONTAINER': '1',
                                               'TTS_STORY_PUBLIC_ORIGIN': 'https://tts.example.test'})
    client = app_module.app.test_client()
    assert client.get('/api/system/status', headers={'Host': 'elsewhere.example.test'}).status_code == 403
    headers = {'Host': 'tts.example.test', 'Origin': 'https://tts.example.test'}
    assert client.get('/api/system/status', headers=headers).status_code == 200
    headers['Origin'] = 'https://elsewhere.example.test'
    assert client.get('/api/system/status', headers=headers).status_code == 403


def test_health_is_local_and_does_not_require_the_browser_password():
    app_module._configure_network_access([], {'TTS_STORY_CONTAINER': '1',
                                               'TTS_STORY_LAN_PASSWORD': 'example-password-123'})
    client = app_module.app.test_client()
    assert client.get('/healthz').status_code == 200
    assert client.get('/api/system/status').status_code == 401
    assert client.get('/healthz', environ_base={'REMOTE_ADDR': '172.20.0.1'}).status_code == 401
