"""Verify hosted Kokoro catalog, validation and preview without paid requests."""
import io
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import replicate_api
from src.voice_manager import VOICES


def test_hosted_catalog_contains_entire_schema_but_no_local_extras():
    groups = replicate_api.replicate_kokoro_voice_catalog()
    hosted = [v for code, group in groups.items() for v in group['voices'] if v.startswith(code)]
    assert len(hosted) == 46
    assert set(hosted) == set(replicate_api.REPLICATE_KOKORO_VOICES)
    assert 'hm_psi' in groups['h']['voices'] and 'im_nicola' in groups['i']['voices']
    assert 'af_heart' in VOICES['american_english']['voices'] and 'af_heart' not in hosted
    assert all('custom_voices' not in group for group in groups.values())


def test_generation_guard_rejects_explicit_local_voice_and_preserves_local_support():
    from app import _validate_voice_assignments_for_engine

    text = '[narrator]The new day begins.[/narrator]'
    local = {'narrator': {'voice': 'af_heart'}}
    assert not _validate_voice_assignments_for_engine('kokoro', text, local, {})
    with pytest.raises(ValueError, match="af_heart.*Replicate.*narrator"):
        _validate_voice_assignments_for_engine('kokoro_replicate', text, local, {})
    assert not _validate_voice_assignments_for_engine('kokoro_replicate', text, {}, {})


def test_batch_applies_hosted_default_and_checks_all_voices_before_any_request(tmp_path, monkeypatch):
    client = replicate_api.ReplicateAPI('test-only')
    segments = [{'speaker': s, 'chunks': ['Test.']} for s in ['narrator', 'passerby']]
    observed = []
    monkeypatch.setattr(client, '_generate_batch_sequential', lambda chunks, *a: observed.extend(chunks))
    with pytest.raises(ValueError, match='passerby'):
        client.generate_batch(segments, {'passerby': {'voice': 'af_heart'}}, tmp_path)
    assert not observed
    client.generate_batch(segments, {'passerby': {'voice': 'bm_george'}}, tmp_path)
    assert [chunk['voice'] for chunk in observed] == ['af_bella', 'bm_george']


def test_quick_preview_returns_wav_and_cleans_up_temporary_file(monkeypatch):
    client = replicate_api.ReplicateAPI('test-only')
    calls = []
    downloaded_to = []
    url = 'https://example.invalid/test.wav'
    monkeypatch.setattr(client, 'client', SimpleNamespace(run=lambda model, **kw: calls.append((model, kw)) or url))

    def download(source, output_path):
        assert source == url
        downloaded_to.append(Path(output_path))
        with wave.open(output_path, 'wb') as wav:
            wav.setparams((1, 2, 24000, 0, 'NONE', 'not compressed'))
            wav.writeframes(b'\x01\x00' * 120)

    monkeypatch.setattr(client, '_download_audio', download)
    result = client.generate_audio(text='A test.', voice='af_bella', lang_code='a', speed=1.0, sample_rate=24000)
    assert calls == [(replicate_api.REPLICATE_KOKORO_MODEL, {'input': {'text': 'A test.', 'voice': 'af_bella', 'speed': 1.0}})]
    with wave.open(io.BytesIO(result), 'rb') as wav:
        assert wav.getframerate() == 24000 and wav.getnframes() == 120
    assert not downloaded_to[0].exists()
