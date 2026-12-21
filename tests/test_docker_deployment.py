"""Check container-only network defaults without changing the native listener."""

import pytest

import app as app_module
from scripts.docker_entrypoint import prepare_engines
from src.docker_runtime import ipv4_default_gateway


@pytest.fixture(autouse=True)
def preserve_runtime_config(monkeypatch):
    for key in ('CONTAINER_MODE', 'CONTAINER_ADMIN_GATEWAY', 'LAN_MODE', 'LAN_PASSWORD', 'LAN_PASSWORD_HASH', 'PUBLIC_ORIGIN'):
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


def test_gateway_uses_the_linux_default_route(tmp_path):
    routes = tmp_path / 'route'
    routes.write_text(
        'Iface Destination Gateway Flags\n'
        'eth0 000014AC 00000000 0001\n'
        'eth0 00000000 010014AC 0003\n', encoding='ascii')
    assert ipv4_default_gateway(routes) == '172.20.0.1'
    assert ipv4_default_gateway(tmp_path / 'missing') is None


def test_browser_can_queue_omnivoice_on_the_local_compose_bridge(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, 'ipv4_default_gateway', lambda: '172.20.0.1')
    monkeypatch.setattr(app_module, 'ENGINE_INSTALL_JOBS', {})
    monkeypatch.setattr(app_module, 'ENGINE_INSTALL_LOG_DIR', tmp_path)
    monkeypatch.setattr(app_module, '_engine_setup_catalog', lambda: [{'install_target': 'omnivoice'}])
    started = []

    class InstallThread:
        def __init__(self, *, target, args, **kwargs):
            assert target == app_module._run_engine_install_job
            self.args = args

        def start(self):
            started.append(self.args)

    monkeypatch.setattr(app_module.threading, 'Thread', InstallThread)
    app_module._configure_network_access([], {
        'TTS_STORY_CONTAINER': '1', 'TTS_STORY_CONTAINER_LOCAL_ENGINE_ADMIN': '1',
    })
    headers = {
        'Host': '127.0.0.1:5002', 'Origin': 'http://127.0.0.1:5002',
        'Sec-Fetch-Site': 'same-origin',
    }
    response = app_module.app.test_client().post('/api/engines/install',
        json={'engine': 'omnivoice'}, headers=headers, environ_base={'REMOTE_ADDR': '172.20.0.1'})
    assert response.status_code == 202
    assert started == [(response.json['job_id'], 'omnivoice')]


@pytest.mark.parametrize(('peer', 'overrides', 'extra_env'), [
    ('172.20.0.2', {}, {}),
    ('172.20.0.1', {}, {'TTS_STORY_CONTAINER_LOCAL_ENGINE_ADMIN': '0'}),
    ('172.20.0.1', {}, {'TTS_STORY_PUBLIC_ORIGIN': 'https://tts.example.test'}),
    ('172.20.0.1', {'Origin': ''}, {}),
    ('172.20.0.1', {'Sec-Fetch-Site': 'cross-site'}, {}),
    ('172.20.0.1', {'X-Forwarded-For': '192.0.2.15'}, {}),
])
def test_container_admin_does_not_authorize_remote_or_non_browser_install(monkeypatch, peer, overrides, extra_env):
    monkeypatch.setattr(app_module, 'ipv4_default_gateway', lambda: '172.20.0.1')
    monkeypatch.setattr(app_module, 'load_config', lambda: {})
    app_module._configure_network_access([], {
        'TTS_STORY_CONTAINER': '1', 'TTS_STORY_CONTAINER_LOCAL_ENGINE_ADMIN': '1', **extra_env,
    })
    headers = {'Host': '127.0.0.1:5002', 'Origin': 'http://127.0.0.1:5002',
               'Sec-Fetch-Site': 'same-origin', **overrides}
    response = app_module.app.test_client().post('/api/engines/install',
        json={'engine': 'omnivoice'}, headers=headers, environ_base={'REMOTE_ADDR': peer})
    assert response.status_code == 403


def test_image_workers_refresh_without_replacing_engine_files(tmp_path):
    source, target, kitten = (tmp_path / name for name in ('source', 'volume', 'bundled'))
    worker = source / 'omnivoice' / 'omnivoice_worker.py'
    worker.parent.mkdir(parents=True)
    worker.write_text('first image', encoding='utf-8')
    venv = target / 'omnivoice' / '.venv'
    venv.mkdir(parents=True)
    installed = venv / 'installed'
    installed.touch()
    (kitten / '.venv').mkdir(parents=True)
    (kitten / '.venv' / 'bundled').touch()

    prepare_engines(source, target, kitten)
    worker.write_text('second image', encoding='utf-8')
    (target / 'kitten_tts' / '.ready').unlink()
    prepare_engines(source, target, kitten)
    assert installed.is_file()
    assert (target / 'omnivoice' / worker.name).read_text(encoding='utf-8') == 'second image'
    assert (target / 'kitten_tts' / '.venv' / 'bundled').is_file()
    assert not (target / 'kitten_tts' / '.ready').exists()
