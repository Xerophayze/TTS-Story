import base64
import os
import sqlite3
import subprocess
from pathlib import Path

import pytest

import app as app_module


def _directory_link(link, target):
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        if os.name != 'nt':
            pytest.skip('Creating a directory symlink requires OS privileges')
        result = subprocess.run(['cmd', '/c', 'mklink', '/J', str(link), str(target)], capture_output=True)
        if result.returncode:
            pytest.skip('Creating a test junction is unavailable')


@pytest.fixture
def isolated_roots(monkeypatch, tmp_path):
    output = tmp_path / 'static' / 'audio'
    data = tmp_path / 'data' / 'jobs'
    output.mkdir(parents=True)
    data.mkdir(parents=True)
    (output.parent / 'sentinel').write_text('static')
    (data.parent / 'sentinel').write_text('data')
    monkeypatch.setattr(app_module, 'OUTPUT_DIR', output)
    monkeypatch.setattr(app_module, 'JOBS_DATA_DIR', data)
    return output, data


@pytest.mark.parametrize('path,method', [
    ('/api/library/bad.name', 'delete'),
    ('/api/library/bad.name/word-replacements', 'put'),
    ('/api/jobs/bad.name/delete', 'delete'),
    ('/api/download/bad.name', 'get'),
])
def test_routes_apply_job_identifier_validation(isolated_roots, path, method):
    output, data = isolated_roots
    response = getattr(app_module.app.test_client(), method)(path)
    assert response.status_code == 400
    assert response.json['error'] == 'Invalid job identifier or path'
    assert (output.parent / 'sentinel').read_text() == 'static'
    assert (data.parent / 'sentinel').read_text() == 'data'


@pytest.mark.parametrize('job_id', ['', '.', '..', 'bad.name', 'nested/job', 'nul'])
def test_job_child_rejects_non_identifiers(isolated_roots, job_id):
    output, _ = isolated_roots
    with pytest.raises(ValueError, match='Invalid job identifier'):
        app_module._safe_job_child(output, job_id)


def test_valid_library_delete_stays_inside_job_directories(isolated_roots, monkeypatch, tmp_path):
    output, data = isolated_roots
    (output / 'valid-123').mkdir()
    (data / 'valid-123').mkdir()
    db = tmp_path / 'test.sqlite3'
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE jobs (job_id TEXT)')
    monkeypatch.setattr(app_module, '_get_jobs_db_connection', lambda: sqlite3.connect(db))
    monkeypatch.setattr(app_module, 'jobs', {})
    monkeypatch.setattr(app_module, 'cancel_flags', {})
    monkeypatch.setattr(app_module, 'pause_flags', {})
    monkeypatch.setattr(app_module, 'cancel_events', {})
    response = app_module.app.test_client().delete('/api/library/valid-123')
    assert response.status_code == 200
    assert not (output / 'valid-123').exists()
    assert not (data / 'valid-123').exists()
    assert (output.parent / 'sentinel').exists()
    assert (data.parent / 'sentinel').exists()


def test_escaping_job_symlink_is_rejected(isolated_roots, tmp_path):
    output, data = isolated_roots
    outside = tmp_path / 'outside'
    outside.mkdir()
    link = output / 'alias'
    _directory_link(link, outside)
    try:
        assert app_module.app.test_client().delete('/api/library/alias').status_code == 400
        assert outside.exists()
    finally:
        if os.name == 'nt':
            os.rmdir(link)
        else:
            link.unlink()


def test_canonical_path_escape_is_rejected_without_symlink_privileges(isolated_roots, tmp_path, monkeypatch):
    output, _ = isolated_roots
    original = Path.resolve
    outside = tmp_path / 'outside'
    alias = output.resolve() / 'alias'
    def simulated_resolve(path, *args, **kwargs):
        if path == alias:
            return original(outside, *args, **kwargs)
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'resolve', simulated_resolve)
    assert app_module.app.test_client().delete('/api/library/alias').status_code == 400


def test_job_file_rejects_traversal_and_symlink(tmp_path):
    job = tmp_path / 'job'
    job.mkdir()
    with pytest.raises(ValueError):
        app_module._safe_job_file(job, '../secret')
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'secret').write_text('secret')
    link = job / 'alias'
    _directory_link(link, outside)
    try:
        with pytest.raises(ValueError):
            app_module._safe_job_file(job, 'alias/secret')
    finally:
        if os.name == 'nt':
            os.rmdir(link)
        else:
            link.unlink()


def test_local_host_and_origin_are_restricted(monkeypatch):
    monkeypatch.setitem(app_module.app.config, 'TTS_STORY_LAN_MODE', False)
    client = app_module.app.test_client()
    assert client.get('/does-not-exist', headers={'Host': 'evil.example:5000'}).status_code == 403
    assert client.post('/does-not-exist', headers={'Origin': 'https://evil.example'}).status_code == 403
    assert client.get('/does-not-exist', headers={'Origin': 'http://localhost'}).status_code == 404
    assert client.get('/does-not-exist', headers={'Sec-Fetch-Site': 'cross-site'}).status_code == 403
    assert client.get('/does-not-exist', headers={'Host': 'localhost'},
                      environ_base={'REMOTE_ADDR': '192.0.2.15'}).status_code == 403
    assert client.get('/does-not-exist', headers={'X-Forwarded-For': '192.0.2.15'}).status_code == 403
    response = client.get('/api/does-not-exist')
    assert response.headers['Cache-Control'] == 'no-store'
    assert response.headers['X-Frame-Options'] == 'DENY'


def test_lan_requires_acknowledgment_and_supports_optional_password(monkeypatch):
    with pytest.raises(SystemExit):
        app_module._configure_network_access(['--listen-lan'], {}, input_fn=lambda _: 'no')
    monkeypatch.setitem(app_module.app.config, 'TTS_STORY_LAN_MODE', False)
    monkeypatch.setitem(app_module.app.config, 'TTS_STORY_LAN_PASSWORD', '')
    monkeypatch.setitem(app_module.app.config, 'TTS_STORY_PUBLIC_ORIGIN', '')
    assert app_module._configure_network_access(['--listen-lan', '--acknowledge-lan-risk'],
                                                {'TTS_STORY_LAN_PASSWORD': 'long-test-password'}) == '0.0.0.0'
    client = app_module.app.test_client()
    assert client.get('/does-not-exist').status_code == 401
    basic = base64.b64encode(b'tts:long-test-password').decode()
    assert client.get('/does-not-exist', headers={'Authorization': 'Basic ' + basic}).status_code == 404
    assert client.get('/does-not-exist', headers={'Origin': 'https://evil.example', 'Authorization': 'Basic ' + basic}).status_code == 403


def test_network_defaults_are_loopback_and_no_password(monkeypatch):
    monkeypatch.setitem(app_module.app.config, 'TTS_STORY_LAN_MODE', False)
    monkeypatch.setitem(app_module.app.config, 'TTS_STORY_LAN_PASSWORD', '')
    monkeypatch.setitem(app_module.app.config, 'TTS_STORY_PUBLIC_ORIGIN', '')
    assert app_module._configure_network_access([], {}) == '127.0.0.1'
    assert not app_module.app.config['TTS_STORY_LAN_MODE']
    assert not app_module.app.config['TTS_STORY_LAN_PASSWORD']
    with pytest.raises(SystemExit):
        app_module._configure_network_access(['--listen-lan', '--acknowledge-lan-risk'],
                                             {'TTS_STORY_LAN_PASSWORD': 'short'})


def test_lan_settings_require_local_consent_and_store_only_password_hash(monkeypatch):
    saved = dict(app_module.DEFAULT_CONFIG)
    monkeypatch.setattr(app_module, 'load_config', lambda: dict(saved))
    monkeypatch.setattr(app_module, 'save_config', lambda config: saved.update(config))
    for key, value in [('TTS_STORY_LAN_MODE', False), ('TTS_STORY_LAN_PASSWORD', ''),
                       ('TTS_STORY_LAN_PASSWORD_HASH', ''), ('TTS_STORY_PUBLIC_ORIGIN', '')]:
        monkeypatch.setitem(app_module.app.config, key, value)
    client = app_module.app.test_client()
    assert client.post('/api/security/lan', json={'enabled': True}).status_code == 400
    assert not saved['lan_access_enabled']
    assert client.post('/api/security/lan', json={'enabled': True, 'acknowledge_risks': True,
                                                 'password': 'short'}).status_code == 400
    password = 'example-secure-password'
    response = client.post('/api/security/lan', json={'enabled': True, 'acknowledge_risks': True,
                                                       'password': password})
    assert response.status_code == 200 and response.json['restart_required']
    assert saved['lan_access_enabled'] and saved['lan_access_risk_acknowledged']
    assert saved['lan_password_hash'] and password not in saved['lan_password_hash']
    assert client.get('/api/settings').json['settings']['lan_password_hash'] == ''
    assert client.post('/api/settings', json={'lan_access_enabled': True}).status_code == 403
    assert app_module._configure_network_access([], {}, saved_config=saved) == '0.0.0.0'
    basic = base64.b64encode(f'tts:{password}'.encode()).decode()
    assert client.get('/api/security/lan').status_code == 401
    headers = {'Authorization': 'Basic ' + basic}
    assert client.get('/api/security/lan', headers=headers).json['can_manage'] is True
    remote = {'REMOTE_ADDR': '192.0.2.10'}
    assert client.get('/api/security/lan', headers=headers, environ_base=remote).json['can_manage'] is False
    assert client.post('/api/security/lan', json={'enabled': False}, headers=headers,
                       environ_base=remote).status_code == 403
    assert client.post('/api/security/lan', json={'enabled': False}, headers=headers).status_code == 200
    assert not saved['lan_access_enabled']


def test_saved_lan_enabled_without_acknowledgment_cannot_start():
    with pytest.raises(SystemExit):
        app_module._configure_network_access([], {}, saved_config={'lan_access_enabled': True})


def test_forwarded_loopback_does_not_grant_local_admin():
    with app_module.app.test_request_context('/', environ_base={'REMOTE_ADDR': '127.0.0.1'},
                                             headers={'X-Forwarded-For': '198.51.100.8'}):
        assert app_module._is_local_management_request() is False
    with app_module.app.test_request_context('/', environ_base={'REMOTE_ADDR': '127.0.0.1'}):
        assert app_module._is_local_management_request() is True
